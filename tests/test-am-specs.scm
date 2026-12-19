;;; test-am-specs.scm
;;;
;;; The operations protocol of nanograd-autograd and nanograd-layer on
;;; lazy tensors: the operations a lazy tensor provides, each operation
;;; on lazy operands against the strict operation (values and gradients,
;;; through make-am-function), strict tensors among lazy operands, a
;;; tensor kind without methods, and dense and sequential specs applied
;;; to lazy inputs and lazy variable trees.

(import scheme (chicken base) (chicken condition) (chicken format))
(import test)
(import (only srfi-1 iota every list-tabulate))
(import srfi-4)
(import yasos)
(import (only array-morphisms-core morph-from-list))
(import (prefix array-morphisms-grad am:))
(import nanograd-autograd)
(import nanograd-spec)
(import (only nanograd-layer make-dense-spec make-sequential-spec make-tanh make-gelu
              make-silu make-relu make-sigmoid make-identity dense-forward layer-norm))
(import nanograd-array-morphisms)

;;;; ============================================================
;;;; Helpers
;;;; ============================================================

(define (close? a b #!optional (tol 1e-12))
  (and (= (length a) (length b))
       (every (lambda (x y) (<= (abs (- x y)) (* tol (max 1.0 (abs x) (abs y))))) a b)))

(define (values-of t) (f64vector->list (tensor-data t)))

(define (grad-of t)
  (let ((g (tensor-grad t)))
    (if g (f64vector->list g) '())))

;; An f64 tensor of SHAPE with values offset + 1.3 sin(0.7 (i + 1)), so
;; that every operand has positive and negative entries of different
;; sizes.
(define (tensor-of shape offset #!key (requires-grad? #t))
  (make-base-tensor (list->f64vector (list-tabulate (apply * shape)
                                                    (lambda (i) (+ offset (* 1.3 (sin (* 0.7 (+ i 1))))))))
                    shape 'f64 requires-grad?))

(define (copy-of t)
  (make-base-tensor (list->f64vector (values-of t)) (tensor-shape t) 'f64
                    (tensor-requires-grad? t)))

(define (lazy-of t)
  (get-or-make-lazy
   (am:make-var (morph-from-list (values-of t) (tensor-shape t) 'f64)
                (tensor-requires-grad? t))))

;; Applies F to the strict tensors INPUTS and, through a compiled
;; function, to lazy versions of them.  The loss is sum(y * y).  True
;; when the outputs and the gradients of every input that requires
;; gradients agree.
(define (same-as-strict? f inputs #!optional (tol 1e-12))
  (let* ((names (map (lambda (i) (string->symbol (sprintf "in~a" i))) (iota (length inputs))))
         (strict (map copy-of inputs))
         (y (apply f strict))
         (loss (sum-tensor (mul y y)))
         (wrt (let loop ((ns names) (ts inputs) (acc '()))
                (cond ((null? ns) (reverse acc))
                      ((tensor-requires-grad? (car ts)) (loop (cdr ns) (cdr ts) (cons (car ns) acc)))
                      (else (loop (cdr ns) (cdr ts) acc)))))
         (fn (make-am-function
              (lambda (args)
                (let* ((ly (apply f (map (lambda (n) (cdr (assq n args))) names)))
                       (v (lazy-tensor-morph-variable ly)))
                  `((loss . ,(am:var-sum (am:var* v v))) (y . ,ly))))
              wrt: wrt scalar-output: 'loss)))
    (backward! loss)
    (let-values (((outs grads) (am-function-call fn (map cons names inputs))))
      (and (close? (values-of (cdr (assq 'y outs))) (values-of y) tol)
           (close? (values-of (cdr (assq 'loss outs))) (values-of loss) tol)
           (every (lambda (n)
                    (let ((i (list-index-of n names)))
                      (close? (values-of (cdr (assq n grads))) (grad-of (list-ref strict i)) tol)))
                  wrt)))))

(define (list-index-of x xs)
  (let loop ((xs xs) (i 0))
    (if (eq? (car xs) x) i (loop (cdr xs) (+ i 1)))))

(define (raises? thunk)
  (condition-case (begin (thunk) #f)
    ((exn) #t)))

;;;; ============================================================
;;;; Tests
;;;; ============================================================

(test-group "operations a lazy tensor provides"
  (let ((names (protocol (lazy-of (tensor-of '(2) 0.0)))))
    (for-each
     (lambda (op)
       (test-assert (sprintf "~a" op) (memq op names)))
     '(tensor-add tensor-sub tensor-mul tensor-matmul tensor-scale
       tensor-relu tensor-tanh tensor-sigmoid tensor-gelu tensor-silu
       tensor-softmax tensor-log-softmax tensor-rmsnorm tensor-slice
       tensor-layer-norm tensor-dense-forward))))

(test-group "element-wise operations against the strict ones"
  (test-assert "add" (same-as-strict? add (list (tensor-of '(2 3) 0.1) (tensor-of '(2 3) -0.4))))
  (test-assert "sub" (same-as-strict? sub (list (tensor-of '(2 3) 0.1) (tensor-of '(2 3) -0.4))))
  (test-assert "mul" (same-as-strict? mul (list (tensor-of '(2 3) 0.1) (tensor-of '(2 3) -0.4))))
  (test-assert "add of another shape with as many elements (the strict rule)"
    (same-as-strict? add (list (tensor-of '(2 3) 0.1) (tensor-of '(6) 0.3))))
  (test-assert "scale-op" (same-as-strict? (lambda (x) (scale-op x 2.5)) (list (tensor-of '(3 2) 0.2))))
  (test-assert "an operand that does not require gradients"
    (same-as-strict? mul (list (tensor-of '(2 3) 0.1) (tensor-of '(2 3) 0.5 requires-grad?: #f)))))

(test-group "matrix products against the strict ones"
  (test-assert "matrix times matrix"
    (same-as-strict? matmul-op (list (tensor-of '(2 3) 0.1) (tensor-of '(3 4) -0.2))))
  (test-assert "matrix times vector"
    (same-as-strict? matmul-op (list (tensor-of '(2 3) 0.1) (tensor-of '(3) -0.2)))))

(test-group "activations against the strict ones"
  (for-each
   (lambda (name f)
     (test-assert name (same-as-strict? f (list (tensor-of '(3 4) 0.05)))))
   '("relu" "tanh-op" "sigmoid" "gelu" "silu")
   (list relu tanh-op sigmoid gelu silu)))

(test-group "slice-tensor against the strict one"
  (test-assert "rows of a matrix"
    (same-as-strict? (lambda (x) (slice-tensor x 1 2)) (list (tensor-of '(4 3) 0.1))))
  (test-assert "the first entry of a batch (b, l, d)"
    (same-as-strict? (lambda (x) (slice-tensor x 0 1)) (list (tensor-of '(3 2 4) 0.1))))
  (test-assert "out of bounds is an error"
    (raises? (lambda () (slice-tensor (lazy-of (tensor-of '(4 3) 0.1)) 3 2)))))

(test-group "softmax and log-softmax against the strict ones"
  (test-assert "softmax, last axis" (same-as-strict? softmax (list (tensor-of '(3 4) 0.2))))
  (test-assert "softmax, axis 0"
    (same-as-strict? (lambda (x) (softmax x axis: 0)) (list (tensor-of '(3 4) 0.2))))
  (test-assert "softmax of a vector" (same-as-strict? softmax (list (tensor-of '(5) 0.2))))
  (test-assert "log-softmax, last axis" (same-as-strict? log-softmax (list (tensor-of '(3 4) 0.2))))
  (test-assert "log-softmax of a vector" (same-as-strict? log-softmax (list (tensor-of '(5) 0.2)))))

(test-group "normalizations against the strict ones"
  (test-assert "rmsnorm of rows"
    (same-as-strict? rmsnorm (list (tensor-of '(4 3) 0.1) (tensor-of '(3) 1.0))))
  (test-assert "rmsnorm of a batch (b, l, d), epsilon given"
    (same-as-strict? (lambda (x w) (rmsnorm x w epsilon: 1e-3))
                     (list (tensor-of '(2 3 4) 0.1) (tensor-of '(4) 1.0))))
  (test-assert "rmsnorm of a vector" (same-as-strict? rmsnorm (list (tensor-of '(5) 0.1) (tensor-of '(5) 1.0))))
  (test-assert "rmsnorm with a fixed weight (a strict constant)"
    (let ((ones (make-base-tensor (make-f64vector 3 1.0) '(3) 'f64 #f)))
      (same-as-strict? (lambda (x) (rmsnorm x ones)) (list (tensor-of '(4 3) 0.1)))))
  (test-assert "layer-norm"
    (same-as-strict? layer-norm (list (tensor-of '(4 3) 0.1) (tensor-of '(3) 1.0) (tensor-of '(3) -0.2))))
  (test-assert "layer-norm of a batch, epsilon given"
    (same-as-strict? (lambda (x g b) (layer-norm x g b epsilon: 1e-3))
                     (list (tensor-of '(2 3 4) 0.1) (tensor-of '(4) 1.0) (tensor-of '(4) -0.2)))))

(test-group "dense-forward against the strict one"
  (for-each
   (lambda (shape)
     (for-each
      (lambda (act-name act)
        (test-assert (sprintf "input ~a, bias, ~a" shape act-name)
          (same-as-strict? (lambda (w b x) (dense-forward w b act x))
                           (list (tensor-of '(5 3) 0.1) (tensor-of '(5) -0.1) (tensor-of shape 0.2)))))
      '("identity" "tanh" "gelu" "silu")
      (list (make-identity) (make-tanh) (make-gelu) (make-silu)))
     (test-assert (sprintf "input ~a, no bias" shape)
       (same-as-strict? (lambda (w x) (dense-forward w #f (make-identity) x))
                        (list (tensor-of '(5 3) 0.1) (tensor-of shape 0.2)))))
   '((3) (4 3) (2 4 3)))
  (test-assert "only the input lazy, weights strict constants"
    (same-as-strict? (lambda (x) (dense-forward (tensor-of '(5 3) 0.1 requires-grad?: #f)
                                                (tensor-of '(5) -0.1 requires-grad?: #f)
                                                (make-tanh) x))
                     (list (tensor-of '(4 3) 0.2)))))

(test-group "strict tensors among lazy operands"
  (let ((lazy (lazy-of (tensor-of '(2 3) 0.1)))
        (strict-rg (tensor-of '(2 3) 0.3))
        (strict (tensor-of '(2 3) 0.3 requires-grad?: #f)))
    (test-assert "a strict tensor without gradients is a constant: the result is lazy"
      (lazy-tensor? (add lazy strict)))
    (test-assert "in either position"
      (lazy-tensor? (mul strict lazy)))
    (test-assert "a strict tensor that requires gradients is an error"
      (raises? (lambda () (add lazy strict-rg))))
    (test-assert "also as a dense weight"
      (raises? (lambda () (dense-forward (tensor-of '(5 3) 0.1) #f (make-identity) lazy))))))

(test-group "a tensor kind without methods"
  (let ((other (object ((tensor? self) #t) ((strict-tensor? self) #f)
                       ((tensor-shape self) '(2 3)) ((tensor-dtype self) 'f64))))
    (test-assert "add signals an error instead of reading the data"
      (raises? (lambda () (add (tensor-of '(2 3) 0.1 requires-grad?: #f) other))))
    (test-assert "so does rmsnorm"
      (raises? (lambda () (rmsnorm other (tensor-of '(3) 1.0)))))
    (test-assert "and dense-forward"
      (raises? (lambda () (dense-forward (tensor-of '(5 3) 0.1) #f (make-identity) other))))))

(test-group "strict results are unchanged"
  (let ((a (tensor-of '(2 3) 0.1)) (b (tensor-of '(2 3) -0.4)))
    (test-assert "add of strict tensors is strict" (strict-tensor? (add a b)))
    (test-assert "dense-forward of strict tensors is strict"
      (strict-tensor? (dense-forward (tensor-of '(5 3) 0.1) #f (make-identity) a)))))

;;;; Specs applied to a lazy variable tree

;; Applies SPEC with the variables VARS to the strict INPUT, and through
;; a compiled function to a lazy input with vars->lazy of VARS (the tree
;; argument of make-am-function).  The loss is sum(y * y).  True when
;; outputs and every parameter gradient agree.
(define (spec-same-as-strict? spec vars input #!optional (tol 1e-12))
  (let ((f (make-am-function
            (lambda (args)
              (let-values (((y state) (layer-apply spec (cdr (assq 'vars args)) (cdr (assq 'x args)))))
                (let ((v (lazy-tensor-morph-variable y)))
                  `((loss . ,(am:var-sum (am:var* v v))) (y . ,y)))))
            wrt: '(vars) scalar-output: 'loss)))
    (let-values (((outs grads) (am-function-call f `((vars . ,vars) (x . ,input)))))
      (for-each zero-grad! (tree-leaves (vars-params vars)))
      (let-values (((y state) (layer-apply spec vars input)))
        (backward! (sum-tensor (mul y y)))
        (and (close? (values-of (cdr (assq 'y outs))) (values-of y) tol)
             (let ((g (vars-params (cdr (assq 'vars grads)))))
               (every (lambda (path)
                        (close? (values-of (tree-ref g path))
                                (grad-of (tree-ref (vars-params vars) path))
                                tol))
                      (map car (tree-paths (vars-params vars))))))))))

(test-group "dense and sequential specs on lazy inputs"
  (for-each
   (lambda (shape)
     (test-assert (sprintf "dense spec, input ~a" shape)
       (let ((spec (make-dense-spec 3 5 activation: (make-gelu) dtype: 'f64 name: 'd)))
         (spec-same-as-strict? spec (layer-init spec rng: (make-rng 7))
                               (tensor-of shape 0.2 requires-grad?: #f))))
     (test-assert (sprintf "dense spec without bias, input ~a" shape)
       (let ((spec (make-dense-spec 3 5 use-bias: #f init: 'lecun-normal dtype: 'f64 name: 'd)))
         (spec-same-as-strict? spec (layer-init spec rng: (make-rng 8))
                               (tensor-of shape 0.2 requires-grad?: #f)))))
   '((3) (4 3) (2 4 3)))
  (test-assert "sequential spec of three dense layers"
    (let ((spec (make-sequential-spec
                 (list (make-dense-spec 3 6 activation: (make-silu) dtype: 'f64 name: 'l0)
                       (make-dense-spec 6 4 activation: (make-tanh) dtype: 'f64 name: 'l1)
                       (make-dense-spec 4 2 dtype: 'f64 name: 'l2))
                 name: 'net)))
      (spec-same-as-strict? spec (layer-init spec rng: (make-rng 9))
                            (tensor-of '(2 4 3) 0.2 requires-grad?: #f)))))

(test-exit)
