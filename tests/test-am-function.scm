;;; test-am-function.scm
;;;
;;; Compiled functions over nanograd values (make-am-function and
;;; am-function-call of nanograd-array-morphisms): variable trees as
;;; arguments, outputs and gradients against the strict path, gradients
;;; installed into strict tensors and an AdamW step on them, binding
;;; another parameter tree without compiling again, the autograd node of
;;; am-function->op, and uses: truncated backpropagation through time,
;;; a teacher under stop-gradient, scalar loss weights, two losses over
;;; different parameters, gradients with respect to inputs, gradient
;;; accumulation and a compiled optimizer step.  Bindings placed on the
;;; host device as device arrays, called without waiting, with a donated
;;; state and a fetched loss, give the outputs and gradients of the
;;; tensor call.

(import scheme (chicken base) (chicken format))
(import test)
(import (only srfi-1 iota every list-tabulate fold take drop make-list))
(import srfi-4)
(import (prefix array-morphisms-grad am:))
(import nanograd-autograd)
(import nanograd-spec)
(import (only nanograd-layer make-dense-spec make-sequential-spec make-tanh))
(import nanograd-optimizer)
(import nanograd-array-morphisms)
(import (only (chicken condition) condition->list handle-exceptions get-condition-property))
(import (only (chicken string) substring-index))
(import (only datatype cases))
(import array-morphisms-core)
(import (only array-morphisms-device-array host-device device-array? device-get device-array-consumed?
              array-future? future-value completion? block-until-ready!))

;;;; ============================================================
;;;; Helpers
;;;; ============================================================

(define (close? a b #!optional (tol 1e-12))
  (and (= (length a) (length b))
       (every (lambda (x y) (<= (abs (- x y)) (* tol (max 1.0 (abs x) (abs y))))) a b)))

(define (values-of t) (f64vector->list (tensor-data t)))
(define (grad-of t) (f64vector->list (tensor-grad t)))

(define (input-tensor rows cols offset)
  (make-base-tensor (list->f64vector (list-tabulate (* rows cols)
                                                    (lambda (i) (+ offset (sin (* 0.9 (+ i 1)))))))
                    (list rows cols) 'f64 #f))

;; A two-layer network as a spec: dense 3 -> 5 with tanh, dense 5 -> 2.
(define net-spec
  (make-sequential-spec (list (make-dense-spec 3 5 activation: (make-tanh) dtype: 'f64 name: 'l0)
                              (make-dense-spec 5 2 dtype: 'f64 name: 'l1))
                        name: 'net))

(define (fresh-vars seed) (layer-init net-spec rng: (make-rng seed)))

;; The same network written with lazy operations over a lazy parameter
;; tree: y = x W^T + b per layer.
(define (lazy-dense params layer x)
  (let ((w (lazy-tensor-morph-variable (tree-ref params (list layer 'weight))))
        (b (lazy-tensor-morph-variable (tree-ref params (list layer 'bias)))))
    (am:var+ (am:var-matmul x (am:var-transpose w '(1 0))) b)))

(define (lazy-net params x)
  (lazy-dense params 'l1 (am:var-tanh (lazy-dense params 'l0 x))))

;; Outputs: y and the loss sum(y * y).
(define (net-build args)
  (let* ((params (vars-params (cdr (assq 'vars args))))
         (x (lazy-tensor-morph-variable (cdr (assq 'x args))))
         (y (lazy-net params x)))
    `((loss . ,(get-or-make-lazy (am:var-sum (am:var* y y))))
      (y . ,(get-or-make-lazy y)))))

(define (strict-loss vars x)
  (let-values (((y state) (layer-apply net-spec vars x)))
    (values (sum-tensor (mul y y)) y)))

(define (zero-grads! vars)
  (for-each zero-grad! (tree-leaves (vars-params vars))))

;;;; ============================================================
;;;; Tests
;;;; ============================================================

(test-group "vars->lazy"
  (let* ((vars (fresh-vars 1))
         (lazy (vars->lazy vars))
         (w (tree-ref (vars-params vars) '(l0 weight)))
         (lw (tree-ref (vars-params lazy) '(l0 weight))))
    (test-assert "leaves are lazy tensors with the names of the tree"
      (and (lazy-tensor? lw) (equal? (tensor-shape lw) (tensor-shape w))))
    (test-assert "trainable leaves require grad"
      (tensor-requires-grad? lw))
    (f64vector-set! (tensor-data w) 0 42.0)
    (test "the data vector is shared" 42.0 (f64vector-ref (tensor-data lw) 0))))

(test-group "am-function: outputs and gradients against the strict path"
  (let ((f (make-am-function net-build wrt: '(vars) scalar-output: 'loss))
        (vars (fresh-vars 2)))
    (for-each
     (lambda (k)
       (let ((x (input-tensor 4 3 (* 0.3 k))))
         (let-values (((outputs grads) (am-function-call f `((vars . ,vars) (x . ,x)))))
           (zero-grads! vars)
           (let-values (((loss y) (strict-loss vars x)))
             (backward! loss)
             (test-assert (sprintf "call ~a: loss and output equal the strict ones" k)
               (and (close? (values-of (cdr (assq 'loss outputs))) (values-of loss))
                    (close? (values-of (cdr (assq 'y outputs))) (values-of y))))
             (test-assert (sprintf "call ~a: every parameter gradient equals the strict one" k)
               (let ((g (cdr (assq 'vars grads))))
                 (every (lambda (path)
                          (close? (values-of (tree-ref (vars-params g) path))
                                  (grad-of (tree-ref (vars-params vars) path))))
                        (map car (tree-paths (vars-params vars))))))))))
     '(0 1 2))
    (test "one specialization" 1 (length (am-function-specializations f)))))

(test-group "am-function: installed gradients and an AdamW step"
  (let* ((strict-vars (fresh-vars 3))
         (am-vars (fresh-vars 3))
         (f (make-am-function net-build wrt: '(vars) scalar-output: 'loss))
         (opt-strict (make-adamw (tree-leaves (vars-params strict-vars)) learning-rate: 0.01
                                 weight-decay: 0.1))
         (opt-am (make-adamw (tree-leaves (vars-params am-vars)) learning-rate: 0.01
                             weight-decay: 0.1)))
    (do ((k 0 (+ k 1))) ((= k 4))
      (let ((x (input-tensor 4 3 (* 0.2 k))))
        (let-values (((loss y) (strict-loss strict-vars x)))
          (backward! loss)
          (step! opt-strict)
          (zero-grads! strict-vars))
        (am-function-call f `((vars . ,am-vars) (x . ,x)) install-grads?: #t)
        (step! opt-am)
        (zero-grads! am-vars)))
    (test-assert "four steps give the parameters of the strict path"
      (every (lambda (a b) (close? (values-of a) (values-of b) 1e-10))
             (tree-leaves (vars-params strict-vars)) (tree-leaves (vars-params am-vars))))))

(test-group "am-function: other bindings"
  (let* ((f (make-am-function net-build))
         (vars-a (fresh-vars 4))
         (vars-b (fresh-vars 5))
         (x (input-tensor 2 3 0.5))
         (y-of (lambda (vars)
                 (let-values (((o g) (am-function-call f `((vars . ,vars) (x . ,x)) copy?: #t)))
                   (values-of (cdr (assq 'y o)))))))
    (let ((ya (y-of vars-a))
          (yb (y-of vars-b)))
      (test-assert "another parameter tree gives its own outputs"
        (and (close? ya (let-values (((l y) (strict-loss vars-a x))) (values-of y)))
             (close? yb (let-values (((l y) (strict-loss vars-b x))) (values-of y)))
             (not (close? ya yb))))
      (test "without compiling again" 1 (length (am-function-specializations f)))
      (test-assert "copy?: #t results keep their values after later calls"
        (close? ya (let-values (((l y) (strict-loss vars-a x))) (values-of y))))))

  (let* ((f (make-am-function net-build wrt: '(vars) scalar-output: 'loss))
         (vars (fresh-vars 6))
         (x (input-tensor 2 3 0.1))
         (lx (cdr (assq 'x (vars->lazy (list (cons 'x x)))))))
    (let-values (((o1 g1) (am-function-call f `((vars . ,vars) (x . ,x))))
                 ((o2 g2) (am-function-call f `((vars . ,vars) (x . ,lx)))))
      (test-assert "a lazy tensor with a concrete value is an argument like a strict one"
        (close? (values-of (cdr (assq 'loss o1))) (values-of (cdr (assq 'loss o2))))))))

;;;; ============================================================
;;;; The autograd node
;;;; ============================================================

(define (strict-tensor data shape requires-grad?)
  (make-base-tensor (list->f64vector data) shape 'f64 requires-grad?))

(define (copy-tensor t requires-grad?)
  (strict-tensor (f64vector->list (tensor-data t)) (tensor-shape t) requires-grad?))

(define (strict-net vars x)
  (let-values (((y state) (layer-apply net-spec vars x))) y))

;; A strict loss on the network output: sum of log-softmax rows times
;; fixed weights, a loss written on the host side of the graph.
(define host-weights (strict-tensor '(0.3 -1.2 0.8 0.5 -0.4 1.1 0.2 0.9) '(4 2) #f))
(define (host-loss y) (sum-tensor (mul (log-softmax y) host-weights)))

(define (all-grads vars)
  (map (lambda (t) (grad-of t)) (tree-leaves (vars-params vars))))

(define op-build
  (lambda (args)
    (let ((params (vars-params (cdr (assq 'vars args))))
          (x (lazy-tensor-morph-variable (cdr (assq 'x args)))))
      `((y . ,(get-or-make-lazy (lazy-net params x)))))))

(test-group "am-function->op"
  (let ((op (am-function->op (make-am-function op-build))))
    (let* ((vars-a (fresh-vars 7))
           (vars-b (fresh-vars 7))
           (x (input-tensor 4 3 0.2)))
      (zero-grads! vars-a)
      (zero-grads! vars-b)
      (backward! (host-loss (cdr (assq 'y (op `((vars . ,vars-a) (x . ,x)))))))
      (backward! (host-loss (strict-net vars-b x)))
      (test-assert "a host-side loss on the node: parameter gradients equal the strict ones"
        (every (lambda (a b) (close? a b 1e-10)) (all-grads vars-a) (all-grads vars-b)))
      (test-assert "a bound tensor that does not require grad gets none"
        (not (tensor-grad x))))

    (let* ((vars-a (fresh-vars 8))
           (vars-b (fresh-vars 8))
           (xa (copy-tensor (input-tensor 4 3 0.1) #t))
           (xb (copy-tensor xa #t)))
      (zero-grads! vars-a)
      (zero-grads! vars-b)
      (backward! (host-loss (cdr (assq 'y (op `((vars . ,vars-a) (x . ,xa)))))))
      (backward! (host-loss (strict-net vars-b xb)))
      (test-assert "an input that requires grad gets the strict gradient"
        (close? (grad-of xa) (grad-of xb) 1e-10)))

    (let* ((vars-a (fresh-vars 9))
           (vars-b (fresh-vars 9))
           (x1 (input-tensor 4 3 0.0))
           (x2 (input-tensor 4 3 0.7)))
      (zero-grads! vars-a)
      (zero-grads! vars-b)
      (backward! (add (host-loss (cdr (assq 'y (op `((vars . ,vars-a) (x . ,x1))))))
                      (host-loss (cdr (assq 'y (op `((vars . ,vars-a) (x . ,x2))))))))
      (backward! (add (host-loss (strict-net vars-b x1)) (host-loss (strict-net vars-b x2))))
      (test-assert "two nodes of one function in one graph"
        (every (lambda (a b) (close? a b 1e-10)) (all-grads vars-a) (all-grads vars-b))))

    (let* ((frozen (vars-map (lambda (t) (copy-tensor t #f)) (fresh-vars 10)))
           (y (cdr (assq 'y (op `((vars . ,frozen) (x . ,(input-tensor 4 3 0.0))))))))
      (test-assert "with nothing that requires grad, the outputs carry no node"
        (and (not (tensor-requires-grad? y))
             (close? (values-of y) (values-of (strict-net frozen (input-tensor 4 3 0.0)))))))))

;;;; ============================================================
;;;; Uses
;;;; ============================================================

;; Truncated backpropagation through time: h <- tanh(x_t Wx + h Wh) over
;; chunks of two steps, the loss sum_t sum(h_t^2), the state carried
;; between chunks without its graph.
(define (lazy-cell h x wx wh)
  (am:var-tanh (am:var+ (am:var-matmul x wx) (am:var-matmul h wh))))

(define (strict-cell h x wx wh)
  (tanh-op (add (matmul-op x wx) (matmul-op h wh))))

(test-group "truncated backpropagation through time"
  (let* ((mv (lambda (args n) (lazy-tensor-morph-variable (cdr (assq n args)))))
         (f (make-am-function
             (lambda (args)
               (let* ((wx (mv args 'wx)) (wh (mv args 'wh))
                      (h1 (lazy-cell (mv args 'h) (mv args 'x0) wx wh))
                      (h2 (lazy-cell h1 (mv args 'x1) wx wh)))
                 `((loss . ,(get-or-make-lazy (am:var+ (am:var-sum (am:var* h1 h1))
                                                       (am:var-sum (am:var* h2 h2)))))
                   (h . ,(get-or-make-lazy (am:var-stop-gradient h2))))))
             wrt: '(wx wh) scalar-output: 'loss))
         (wx (strict-tensor (list-tabulate 12 (lambda (i) (* 0.4 (sin (+ 1.0 i))))) '(3 4) #t))
         (wh (strict-tensor (list-tabulate 16 (lambda (i) (* 0.3 (cos (+ 2.0 i))))) '(4 4) #t))
         (xs (list-tabulate 6 (lambda (t) (input-tensor 2 3 (* 0.1 t)))))
         (h0 (strict-tensor (make-list 8 0.0) '(2 4) #f)))
    ;; Compiled: gradients summed over the chunks on the host.
    (let loop ((c 0) (h h0) (gx #f) (gh #f) (losses '()))
      (if (< c 3)
          (let-values (((o g) (am-function-call
                               f `((h . ,h) (x0 . ,(list-ref xs (* 2 c))) (x1 . ,(list-ref xs (+ 1 (* 2 c))))
                                   (wx . ,wx) (wh . ,wh)))))
            (let ((sum (lambda (acc t) (if acc (map + acc (values-of t)) (values-of t)))))
              (loop (+ c 1) (cdr (assq 'h o))
                    (sum gx (cdr (assq 'wx g))) (sum gh (cdr (assq 'wh g)))
                    (cons (car (values-of (cdr (assq 'loss o)))) losses))))
          ;; Strict: the graph cut at the chunk boundaries.
          (begin
            (zero-grad! wx)
            (zero-grad! wh)
            (let sloop ((c 0) (h h0) (slosses '()))
              (if (< c 3)
                  (let* ((h1 (strict-cell h (list-ref xs (* 2 c)) wx wh))
                         (h2 (strict-cell h1 (list-ref xs (+ 1 (* 2 c))) wx wh))
                         (l (add (sum-tensor (mul h1 h1)) (sum-tensor (mul h2 h2)))))
                    (backward! l)
                    (sloop (+ c 1) (copy-tensor h2 #f) (cons (car (values-of l)) slosses)))
                  (begin
                    (test-assert "the chunk losses equal the strict ones" (close? losses slosses 1e-10))
                    (test-assert "the summed gradients equal those of the strict model cut at the chunks"
                      (and (close? gx (grad-of wx) 1e-10) (close? gh (grad-of wh) 1e-10)))))))))))

(test-group "several parameter sets, one compile"
  (let ((f (make-am-function net-build))
        (x (input-tensor 3 3 0.4)))
    (test-assert "each seed's tree gives that model's outputs"
      (every (lambda (seed)
               (let ((vars (fresh-vars seed)))
                 (let-values (((o g) (am-function-call f `((vars . ,vars) (x . ,x)))))
                   (close? (values-of (cdr (assq 'y o))) (values-of (strict-net vars x))))))
             '(11 12 13 14)))
    (test "one specialization for all of them" 1 (length (am-function-specializations f)))))

(test-group "a teacher under stop-gradient"
  ;; loss = sum((student(x) - stop(teacher(x)))^2), differentiated with
  ;; respect to the student only.
  (let* ((f (make-am-function
             (lambda (args)
               (let* ((x (lazy-tensor-morph-variable (cdr (assq 'x args))))
                      (s (lazy-net (vars-params (cdr (assq 'student args))) x))
                      (t (am:var-stop-gradient (lazy-net (vars-params (cdr (assq 'teacher args))) x)))
                      (d (am:var- s t)))
                 `((loss . ,(get-or-make-lazy (am:var-sum (am:var* d d)))))))
             wrt: '(student) scalar-output: 'loss))
         (student (fresh-vars 15))
         (teacher (fresh-vars 16))
         (x (input-tensor 4 3 0.3)))
    (let-values (((o g) (am-function-call f `((student . ,student) (teacher . ,teacher) (x . ,x)))))
      (zero-grads! student)
      (let* ((target (copy-tensor (strict-net teacher x) #f))
             (d (sub (strict-net student x) target)))
        (backward! (sum-tensor (mul d d))))
      (test-assert "the student's gradients are those of a loss with the teacher's outputs as constants"
        (every (lambda (path)
                 (close? (values-of (tree-ref (vars-params (cdr (assq 'student g))) path))
                         (grad-of (tree-ref (vars-params student) path)) 1e-10))
               (map car (tree-paths (vars-params student)))))
      (test-assert "the teacher gets no gradient" (not (assq 'teacher g))))))

(test-group "scalar loss weights as arguments"
  ;; loss = a * sum(y^2) + b * sum(y), with a and b of shape (1).
  (let ((f (make-am-function
            (lambda (args)
              (let* ((y (lazy-net (vars-params (cdr (assq 'vars args)))
                                  (lazy-tensor-morph-variable (cdr (assq 'x args)))))
                     (a (lazy-tensor-morph-variable (cdr (assq 'a args))))
                     (b (lazy-tensor-morph-variable (cdr (assq 'b args)))))
                `((loss . ,(get-or-make-lazy (am:var+ (am:var* a (am:var-sum (am:var* y y)))
                                                      (am:var* b (am:var-sum y))))))))
            wrt: '(vars) scalar-output: 'loss))
        (vars (fresh-vars 17))
        (x (input-tensor 4 3 0.1)))
    (test-assert "changing the weights between calls changes the loss and gradients accordingly"
      (every (lambda (ab)
               (let-values (((o g) (am-function-call f `((vars . ,vars) (x . ,x)
                                                         (a . ,(strict-tensor (list (car ab)) '(1) #f))
                                                         (b . ,(strict-tensor (list (cadr ab)) '(1) #f))))))
                 (zero-grads! vars)
                 (let* ((y (strict-net vars x))
                        (l (add (scale-op (sum-tensor (mul y y)) (car ab))
                                (scale-op (sum-tensor y) (cadr ab)))))
                   (backward! l)
                   (and (close? (values-of (cdr (assq 'loss o))) (values-of l) 1e-10)
                        (every (lambda (a b) (close? (values-of a) (grad-of b) 1e-10))
                               (tree-leaves (vars-params (cdr (assq 'vars g))))
                               (tree-leaves (vars-params vars)))))))
             '((1.0 0.0) (0.5 2.0) (0.0 -1.0) (3.0 0.25))))
    (test "one specialization" 1 (length (am-function-specializations f)))))

;; A head after the network: dense 2 -> 3.
(define head-spec (make-dense-spec 2 3 dtype: 'f64 name: 'head))

(test-group "two losses over different parameters"
  ;; One expression, sum(head(net(x))^2); one function differentiates the
  ;; body, another the head.
  (let* ((build (lambda (args)
                  (let* ((y (lazy-net (vars-params (cdr (assq 'body args)))
                                      (lazy-tensor-morph-variable (cdr (assq 'x args)))))
                         (h (lazy-dense (list (cons 'head (vars-params (cdr (assq 'head args))))) 'head y)))
                    `((loss . ,(get-or-make-lazy (am:var-sum (am:var* h h))))))))
         (f-body (make-am-function build wrt: '(body) scalar-output: 'loss))
         (f-head (make-am-function build wrt: '(head) scalar-output: 'loss))
         (body (fresh-vars 18))
         (head (layer-init head-spec rng: (make-rng 19)))
         (x (input-tensor 4 3 0.5))
         (bindings `((body . ,body) (head . ,head) (x . ,x))))
    (let-values (((o1 g1) (am-function-call f-body bindings copy?: #t))
                 ((o2 g2) (am-function-call f-head bindings copy?: #t)))
      (zero-grads! body)
      (zero-grads! head)
      (let-values (((h state) (layer-apply head-spec head (strict-net body x))))
        (backward! (sum-tensor (mul h h))))
      (test-assert "each function's gradients equal the strict ones for its parameters"
        (and (every (lambda (a b) (close? (values-of a) (grad-of b) 1e-10))
                    (tree-leaves (vars-params (cdr (assq 'body g1)))) (tree-leaves (vars-params body)))
             (every (lambda (a b) (close? (values-of a) (grad-of b) 1e-10))
                    (tree-leaves (vars-params (cdr (assq 'head g2)))) (tree-leaves (vars-params head)))))
      (test-assert "and only for them"
        (and (equal? (map car g1) '(body)) (equal? (map car g2) '(head)))))))

(test-group "gradients with respect to an input"
  (let* ((f (make-am-function net-build wrt: '(x) scalar-output: 'loss))
         (vars (fresh-vars 20))
         (x (input-tensor 2 3 0.2))
         (loss-at (lambda (data)
                    (let ((y (strict-net vars (make-base-tensor (list->f64vector data) '(2 3) 'f64 #f))))
                      (car (values-of (sum-tensor (mul y y)))))))
         (fd (map (lambda (i)
                    (let ((at (lambda (d) (loss-at (map (lambda (v j) (if (= i j) (+ v d) v))
                                                        (values-of x) (iota 6))))))
                      (/ (- (at 1e-6) (at -1e-6)) 2e-6)))
                  (iota 6))))
    (let-values (((o g) (am-function-call f `((vars . ,vars) (x . ,x)))))
      (test-assert "the gradient of a data input matches finite differences"
        (close? (values-of (cdr (assq 'x g))) fd 1e-6))
      (test-assert "the parameters get none" (not (assq 'vars g))))))

(test-group "gradient accumulation over micro-batches"
  ;; The loss sum(y^2) adds over rows, so the gradients of three calls on
  ;; two rows each add up to those of one call on all six.
  (let* ((f (make-am-function net-build wrt: '(vars) scalar-output: 'loss))
         (vars (fresh-vars 21))
         (rows (list-tabulate 18 (lambda (i) (sin (* 0.37 (+ i 1))))))
         (batch (lambda (from n) (make-base-tensor (list->f64vector (take (drop rows (* 3 from)) (* 3 n)))
                                                   (list n 3) 'f64 #f)))
         (slots (list-tabulate 3 (lambda (k) (make-base-tensor (make-f64vector 4 0.0) '(2 2) 'f64 #f))))
         (summed (let loop ((k 0) (acc #f))
                   (if (= k 3)
                       acc
                       (let-values (((o g) (am-function-call f `((vars . ,vars) (x . ,(batch (* 2 k) 2)))
                                                             into: `((y . ,(list-ref slots k))))))
                         (loop (+ k 1)
                               (let ((gs (map values-of (tree-leaves (vars-params (cdr (assq 'vars g)))))))
                                 (if acc (map (lambda (a b) (map + a b)) acc gs) gs))))))))
    (let-values (((o g) (am-function-call f `((vars . ,vars) (x . ,(batch 0 6))))))
      (test-assert "the summed gradients equal those of the whole batch"
        (every (lambda (a b) (close? a (values-of b) 1e-10))
               summed (tree-leaves (vars-params (cdr (assq 'vars g))))))
      (test-assert "outputs written into: keep each micro-batch's values"
        (close? (apply append (map values-of slots)) (values-of (cdr (assq 'y o))) 1e-10))
      (test "two specializations, one per batch size" 2 (length (am-function-specializations f))))))

(test-group "a compiled optimizer step"
  ;; AdamW written as a function of the parameter, its gradient, the
  ;; moments and the step's scalars, its outputs written into the
  ;; parameter and moment vectors it also reads.
  (let* ((b1 0.9) (b2 0.999) (eps 1e-8) (lr 0.01) (wd 0.1)
         (mv (lambda (args n) (lazy-tensor-morph-variable (cdr (assq n args)))))
         (f (make-am-function
             (lambda (args)
               (let* ((p (mv args 'p)) (g (mv args 'g)) (m (mv args 'm)) (v (mv args 'v))
                      (s (lambda (n) (mv args n)))
                      (m2 (am:var+ (am:var* (s 'b1) m) (am:var* (s 'c1) g)))
                      (v2 (am:var+ (am:var* (s 'b2) v) (am:var* (s 'c2) (am:var* g g))))
                      (update (am:var/ (am:var/ m2 (s 'bc1))
                                       (am:var+ (am:var-sqrt (am:var/ v2 (s 'bc2))) (s 'eps))))
                      (p2 (am:var- (am:var* (s 'decay) p) (am:var* (s 'lr) update))))
                 `((p . ,(get-or-make-lazy p2)) (m . ,(get-or-make-lazy m2)) (v . ,(get-or-make-lazy v2)))))))
         (init (list-tabulate 6 (lambda (i) (* 0.5 (sin (+ 1.0 i))))))
         (p-ref (make-base-tensor (list->f64vector init) '(2 3) 'f64 #t))
         (p (make-base-tensor (list->f64vector init) '(2 3) 'f64 #f))
         (m (make-base-tensor (make-f64vector 6 0.0) '(2 3) 'f64 #f))
         (v (make-base-tensor (make-f64vector 6 0.0) '(2 3) 'f64 #f))
         (opt (make-adamw (list p-ref) learning-rate: lr beta1: b1 beta2: b2 epsilon: eps weight-decay: wd))
         (scalar (lambda (x) (make-base-tensor (f64vector x) '(1) 'f64 #f))))
    (do ((t 1 (+ t 1))) ((> t 4))
      (let ((g (list-tabulate 6 (lambda (i) (cos (* 0.7 (+ i t)))))))
        (set-grad! p-ref (list->f64vector g))
        (step! opt)
        (am-function-call f `((p . ,p) (g . ,(make-base-tensor (list->f64vector g) '(2 3) 'f64 #f))
                              (m . ,m) (v . ,v)
                              (b1 . ,(scalar b1)) (c1 . ,(scalar (- 1.0 b1)))
                              (b2 . ,(scalar b2)) (c2 . ,(scalar (- 1.0 b2)))
                              (bc1 . ,(scalar (- 1.0 (expt b1 t)))) (bc2 . ,(scalar (- 1.0 (expt b2 t))))
                              (eps . ,(scalar eps)) (lr . ,(scalar lr)) (decay . ,(scalar (- 1.0 (* lr wd)))))
                          into: `((p . ,p) (m . ,m) (v . ,v)))))
    (test-assert "four steps written into the parameter equal nanograd's AdamW"
      (close? (values-of p) (values-of p-ref) 1e-12))))

;;;; ============================================================
;;;; Placed bindings and calls that do not wait
;;;; ============================================================

(define (array-values m)
  (cases array-morphism m
    (concrete-array (data shape strides offset dtype alloc-id batch-axis)
      (map (lambda (i)
             (typed-vector-ref data dtype
                               (multi-to-linear-index (linear-to-multi-index i shape) strides offset)))
           (iota (shape-size shape))))
    (else (error 'array-values "not a concrete array"))))

(define (device-values v)
  (cond ((device-array? v) (array-values (device-get v)))
        ((array-future? v) (array-values (future-value v)))
        (else (error 'device-values "not a device array or an array future"))))

(define (error-message thunk)
  (handle-exceptions e (get-condition-property e 'exn 'message "") (thunk) #f))

;; A network with a state argument h of the output's shape: the output
;; h-next = tanh(y + h) can be written over h.
(define (state-build args)
  (let* ((params (vars-params (cdr (assq 'vars args))))
         (x (lazy-tensor-morph-variable (cdr (assq 'x args))))
         (h (lazy-tensor-morph-variable (cdr (assq 'h args))))
         (y (lazy-net params x))
         (h-next (am:var-tanh (am:var+ y h))))
    `((loss . ,(get-or-make-lazy (am:var+ (am:var-sum (am:var* y y)) (am:var-sum (am:var* h-next h-next)))))
      (y . ,(get-or-make-lazy y))
      (h-next . ,(get-or-make-lazy h-next)))))

(define (state-tensor offset)
  (make-base-tensor (list->f64vector (list-tabulate 8 (lambda (i) (* 0.4 (cos (+ offset (* 0.3 i)))))))
                    '(4 2) 'f64 #f))

(define (flat-leaf-name path)
  (string->symbol (string-append "vars/" (path->string (cons 'params path)))))

(test-group "am-function-call/async on placed bindings"
  (let* ((f (make-am-function state-build wrt: '(vars h) scalar-output: 'loss donate: '((h-next . h))))
         (vars (fresh-vars 11))
         (x (input-tensor 4 3 0.25))
         (h (state-tensor 0.0))
         (paths (map car (tree-paths (vars-params vars))))
         (placed (am-function-place f `((vars . ,vars) (x . ,x) (h . ,h)) (host-device)))
         (arrays (am-function-placed-arrays placed)))
    (test-assert "every leaf is a device array under its flat name"
      (and (every (lambda (p) (device-array? (cdr (assq (flat-leaf-name p) arrays)))) paths)
           (device-array? (cdr (assq 'x arrays)))
           (device-array? (cdr (assq 'h arrays)))))
    (let loop ((k 0) (h h) (replace '()) (h-array (cdr (assq 'h arrays))))
      (when (< k 2)
        (let-values (((ref-outs ref-grads) (am-function-call f `((vars . ,vars) (x . ,x) (h . ,h)) copy?: #t))
                     ((outs grads completion) (am-function-call/async f placed fetch: '(loss) replace: replace)))
          (test-assert (sprintf "call ~a: a completion, a fetched future and device arrays" k)
            (and (completion? completion)
                 (array-future? (cdr (assq 'loss outs)))
                 (device-array? (cdr (assq 'y outs)))
                 (device-array? (cdr (assq 'h-next outs)))))
          (block-until-ready! completion)
          (test-assert (sprintf "call ~a: the donated argument is consumed" k)
            (device-array-consumed? h-array))
          (test-assert (sprintf "call ~a: outputs equal those of am-function-call" k)
            (every (lambda (n) (equal? (device-values (cdr (assq n outs))) (values-of (cdr (assq n ref-outs)))))
                   '(loss y h-next)))
          (test-assert (sprintf "call ~a: parameter gradients equal those of am-function-call" k)
            (let ((g (vars-params (cdr (assq 'vars ref-grads)))))
              (every (lambda (p)
                       (equal? (device-values (cdr (assq (flat-leaf-name p) grads)))
                               (values-of (tree-ref g p))))
                     paths)))
          (test-assert (sprintf "call ~a: the gradient of the state equals that of am-function-call" k)
            (equal? (device-values (cdr (assq 'h grads))) (values-of (cdr (assq 'h ref-grads)))))
          ;; The next call takes the donated output in place of h.
          (let ((h-next (cdr (assq 'h-next outs))))
            (loop (+ k 1) (cdr (assq 'h-next ref-outs)) `((h . ,h-next)) h-next)))))
    (test "one specialization for the placed calls and the tensor calls"
          1 (length (am-function-specializations f)))
    (test-assert "replace: an argument that is not bound is refused by name"
      (let ((m (error-message (lambda () (am-function-call/async f placed replace: `((w . ,x)))))))
        (and m (substring-index "replace: w is not an argument" m))))
    (test-assert "replace: a variable tree is refused by name"
      (let ((m (error-message (lambda () (am-function-call/async f placed replace: `((vars . ,vars)))))))
        (and m (substring-index "vars is a variable tree" m))))
    (test-assert "placed bindings are tied to their function"
      (let ((m (error-message (lambda () (am-function-call/async (make-am-function state-build) placed)))))
        (and m (substring-index "another compiled function" m))))
    (test-assert "a binding that is not a tensor, a tree or a device array is refused by name"
      (let ((m (error-message (lambda () (am-function-place f `((x . 3)) (host-device))))))
        (and m (substring-index "the binding x is not" m))))))

(test-exit)
