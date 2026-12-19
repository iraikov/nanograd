;;; test-am-losses.scm
;;;
;;; The lazy losses of nanograd-array-morphisms against the strict ones
;;; of nanograd-autograd, through compiled functions: softmax
;;; cross-entropy with one-hot targets or class indices, row weights and
;;; each reduction; stablemax cross-entropy; binary cross-entropy on logits; and the in-graph
;;; check that the target class attains the row maximum.

(import scheme (chicken base) (chicken format))
(import test)
(import (only srfi-1 iota every list-tabulate))
(import srfi-4)
(import (only array-morphisms-core morph-from-list))
(import (prefix array-morphisms-grad am:))
(import nanograd-autograd)
(import nanograd-array-morphisms)

;;;; ============================================================
;;;; Helpers
;;;; ============================================================

(define (close? a b #!optional (tol 1e-12))
  (and (= (length a) (length b))
       (every (lambda (x y) (<= (abs (- x y)) (* tol (max 1.0 (abs x) (abs y))))) a b)))

(define (values-of t) (f64vector->list (tensor-data t)))
(define (grad-of t) (f64vector->list (tensor-grad t)))

(define (tensor-of shape offset #!key (requires-grad? #t) (scale 1.3))
  (make-base-tensor (list->f64vector (list-tabulate (apply * shape)
                                                    (lambda (i) (+ offset (* scale (sin (* 0.7 (+ i 1))))))))
                    shape 'f64 requires-grad?))

(define (constant-of values shape)
  (make-base-tensor (list->f64vector (map exact->inexact values)) shape 'f64 #f))

(define (copy-of t)
  (make-base-tensor (list->f64vector (values-of t)) (tensor-shape t) 'f64
                    (tensor-requires-grad? t)))

(define (one-hot classes n)
  (constant-of (apply append (map (lambda (c) (map (lambda (j) (if (= j c) 1 0)) (iota n))) classes))
               (list (length classes) n)))

(define (arg args name) (cdr (assq name args)))

;; A compiled function of the logits x and the arguments in EXTRA,
;; whose output loss is (LOSS x extra-args).  The gradient is taken with
;; respect to x.
(define (loss-function loss)
  (make-am-function (lambda (args) `((loss . ,(loss (arg args 'x) args))))
                    wrt: '(x) scalar-output: 'loss))

;; Runs F on X and EXTRA; compares the loss and the gradient of x with
;; those of the strict loss (STRICT-LOSS x).
(define (same-loss? f x extra strict-loss #!optional (tol 1e-12))
  (let* ((xs (copy-of x))
         (l (strict-loss xs)))
    (backward! l)
    (let-values (((outs grads) (am-function-call f (cons (cons 'x x) extra))))
      (and (close? (values-of (arg outs 'loss)) (values-of l) tol)
           (close? (values-of (arg grads 'x)) (grad-of xs) tol)))))

;;;; ============================================================
;;;; Cross-entropy
;;;; ============================================================

(define classes-a '(2 0 3 1 3))
(define classes-b '(0 0 1 2 3))
(define weights-a '(0.5 0.0 1.0 2.0 0.25))
(define weights-b '(1.0 1.0 0.0 0.0 3.0))

(test-group "cross-entropy against the strict loss"
  (let ((x (tensor-of '(5 4) 0.1)))
    (test-assert "one-hot targets, mean (the existing form)"
      (same-loss? (loss-function (lambda (x args) (am-cross-entropy-loss x (arg args 't))))
                  x `((t . ,(one-hot classes-a 4)))
                  (lambda (x) (cross-entropy-loss x (one-hot classes-a 4) from-logits: #t))))
    (test-assert "class indices, mean"
      (same-loss? (loss-function (lambda (x args) (am-cross-entropy-loss x (arg args 't))))
                  x `((t . ,(constant-of classes-a '(5))))
                  (lambda (x) (cross-entropy-loss x (constant-of classes-a '(5)) from-logits: #t))))
    (test-assert "class indices of shape (rows, 1)"
      (same-loss? (loss-function (lambda (x args) (am-cross-entropy-loss x (arg args 't))))
                  x `((t . ,(constant-of classes-a '(5 1))))
                  (lambda (x) (cross-entropy-loss x (constant-of classes-a '(5)) from-logits: #t))))
    (for-each
     (lambda (reduction)
       (test-assert (sprintf "class indices, row weights, ~a" reduction)
         (same-loss? (loss-function (lambda (x args)
                                      (am-cross-entropy-loss x (arg args 't) weights: (arg args 'w)
                                                             reduction: reduction)))
                     x `((t . ,(constant-of classes-a '(5))) (w . ,(constant-of weights-a '(5))))
                     (lambda (x) (cross-entropy-loss x (constant-of classes-a '(5)) from-logits: #t
                                                     reduction: reduction
                                                     mask: (list->f64vector weights-a)))))
       (test-assert (sprintf "one-hot targets, row weights, ~a" reduction)
         (same-loss? (loss-function (lambda (x args)
                                      (am-cross-entropy-loss x (arg args 't) weights: (arg args 'w)
                                                             reduction: reduction)))
                     x `((t . ,(one-hot classes-a 4)) (w . ,(constant-of weights-a '(5))))
                     (lambda (x) (cross-entropy-loss x (one-hot classes-a 4) from-logits: #t
                                                     reduction: reduction
                                                     mask: (list->f64vector weights-a))))))
     '(mean sum))
    (test-assert "weights as a vector captured by the program"
      (same-loss? (loss-function (lambda (x args)
                                   (am-cross-entropy-loss x (arg args 't)
                                                          weights: (list->f64vector weights-a)
                                                          reduction: 'sum)))
                  x `((t . ,(constant-of classes-a '(5))))
                  (lambda (x) (cross-entropy-loss x (constant-of classes-a '(5)) from-logits: #t
                                                  reduction: 'sum
                                                  mask: (list->f64vector weights-a)))))
    (test-assert "every weight 0, mean: the loss is 0"
      (let ((f (loss-function (lambda (x args)
                                (am-cross-entropy-loss x (arg args 't) weights: (arg args 'w))))))
        (let-values (((outs grads) (am-function-call f `((x . ,x) (t . ,(constant-of classes-a '(5)))
                                                         (w . ,(constant-of '(0 0 0 0 0) '(5)))))))
          (and (equal? (values-of (arg outs 'loss)) '(0.0))
               (every zero? (values-of (arg grads 'x)))))))
    (test-assert "none: the weighted loss of each row, summing to the sum"
      (let ((none (loss-function (lambda (x args)
                                   (am-cross-entropy-loss x (arg args 't) weights: (arg args 'w)
                                                          reduction: 'none))))
            (args `((t . ,(constant-of classes-a '(5))) (w . ,(constant-of weights-a '(5))))))
        (let-values (((outs grads) (am-function-call none (cons (cons 'x x) args))))
          (let ((per (values-of (arg outs 'loss)))
                (total (values-of (cross-entropy-loss (copy-of x) (constant-of classes-a '(5))
                                                      from-logits: #t reduction: 'sum
                                                      mask: (list->f64vector weights-a)))))
            (and (= (length per) 5) (close? (list (apply + per)) total))))))))

(test-group "cross-entropy: targets and weights rebound between calls"
  (let ((f (loss-function (lambda (x args)
                            (am-cross-entropy-loss x (arg args 't) weights: (arg args 'w)
                                                   reduction: 'sum)))))
    (for-each
     (lambda (k classes weights)
       (let ((x (tensor-of '(5 4) (* 0.3 k))))
         (test-assert (sprintf "call ~a" k)
           (same-loss? f x `((t . ,(constant-of classes '(5))) (w . ,(constant-of weights '(5))))
                       (lambda (x) (cross-entropy-loss x (constant-of classes '(5)) from-logits: #t
                                                       reduction: 'sum
                                                       mask: (list->f64vector weights)))))))
     '(0 1 2) (list classes-a classes-b classes-a) (list weights-a weights-b weights-b))
    (test "one specialization" 1 (length (am-function-specializations f)))))

(test-group "cross-entropy: integer class indices"
  (let* ((x (tensor-of '(5 4) 0.1))
         (ids (get-or-make-lazy (am:make-var (morph-from-list classes-a '(5) 's32) #f)))
         (f (loss-function (lambda (x args) (am-cross-entropy-loss x ids reduction: 'sum)))))
    (test-assert "s32 indices give the loss of float indices"
      (same-loss? f x '()
                  (lambda (x) (cross-entropy-loss x (constant-of classes-a '(5)) from-logits: #t
                                                  reduction: 'sum))))))

;;;; ============================================================
;;;; Stablemax cross-entropy
;;;; ============================================================

(test-group "stablemax cross-entropy against the strict loss"
  (let ((x (tensor-of '(5 4) 0.1 scale: 2.5))
        ;; logits on both sides of 0, and exactly 0
        (x0 (make-base-tensor (f64vector -2.0 0.0 1.5 -0.5  3.0 -1.0 0.25 0.0  -4.0 -3.0 2.0 1.0
                                         0.0 0.0 0.0 0.0  7.0 -7.0 0.5 -0.5)
                              '(5 4) 'f64 #t))
        (smax (lambda (reduction)
                (loss-function (lambda (x args)
                                 (am-stablemax-cross-entropy-loss x (arg args 't) weights: (arg args 'w)
                                                                  reduction: reduction))))))
    (test-assert "class indices, mean"
      (same-loss? (loss-function (lambda (x args) (am-stablemax-cross-entropy-loss x (arg args 't))))
                  x `((t . ,(constant-of classes-a '(5))))
                  (lambda (x) (stablemax-cross-entropy-loss x (constant-of classes-a '(5))))))
    (test-assert "one-hot targets, mean"
      (same-loss? (loss-function (lambda (x args) (am-stablemax-cross-entropy-loss x (arg args 't))))
                  x `((t . ,(one-hot classes-a 4)))
                  (lambda (x) (stablemax-cross-entropy-loss x (one-hot classes-a 4)))))
    (for-each
     (lambda (reduction)
       (test-assert (sprintf "class indices, row weights, ~a" reduction)
         (same-loss? (smax reduction)
                     x `((t . ,(constant-of classes-a '(5))) (w . ,(constant-of weights-a '(5))))
                     (lambda (x) (stablemax-cross-entropy-loss x (constant-of classes-a '(5))
                                                               reduction: reduction
                                                               mask: (list->f64vector weights-a))))))
     '(mean sum))
    (test-assert "logits at and around 0: values and gradients"
      (same-loss? (smax 'sum)
                  x0 `((t . ,(constant-of classes-b '(5))) (w . ,(constant-of weights-b '(5))))
                  (lambda (x) (stablemax-cross-entropy-loss x (constant-of classes-b '(5))
                                                            reduction: 'sum
                                                            mask: (list->f64vector weights-b)))))
    (test-assert "softmax and stablemax differ"
      (let ((f (loss-function (lambda (x args) (am-stablemax-cross-entropy-loss x (arg args 't))))))
        (let-values (((outs grads) (am-function-call f `((x . ,x) (t . ,(constant-of classes-a '(5)))))))
          (> (abs (- (car (values-of (arg outs 'loss)))
                     (car (values-of (cross-entropy-loss (copy-of x) (constant-of classes-a '(5))
                                                         from-logits: #t)))))
             1e-3))))))

;;;; ============================================================
;;;; Binary cross-entropy on logits
;;;; ============================================================

(test-group "binary cross-entropy against the strict loss"
  (let ((q (tensor-of '(6) -0.2 scale: 3.0))
        (t (constant-of '(1 0 1 1 0 0) '(6)))
        (w (constant-of '(1.0 0.5 0.0 2.0 1.0 0.25) '(6))))
    (test-assert "mean, no weights"
      (same-loss? (loss-function (lambda (q args) (am-binary-cross-entropy-with-logits q (arg args 't))))
                  q `((t . ,t))
                  (lambda (q) (binary-cross-entropy-with-logits q t))))
    (for-each
     (lambda (reduction)
       (test-assert (sprintf "weights, ~a" reduction)
         (same-loss? (loss-function (lambda (q args)
                                      (am-binary-cross-entropy-with-logits
                                       q (arg args 't) weights: (arg args 'w) reduction: reduction)))
                     q `((t . ,t) (w . ,w))
                     (lambda (q) (binary-cross-entropy-with-logits
                                  q t reduction: reduction mask: (tensor-data w))))))
     '(mean sum))
    (test-assert "soft targets"
      (let ((soft (constant-of '(0.2 0.9 0.5 0.0 1.0 0.7) '(6))))
        (same-loss? (loss-function (lambda (q args) (am-binary-cross-entropy-with-logits q (arg args 't))))
                    q `((t . ,soft))
                    (lambda (q) (binary-cross-entropy-with-logits q soft)))))
    (test-assert "logits of +-50 and 0: finite, gradient sigmoid(q) - t"
      (let* ((big (make-base-tensor (f64vector 50.0 -50.0 0.0 50.0 -50.0 0.0) '(6) 'f64 #t))
             (f (loss-function (lambda (q args)
                                 (am-binary-cross-entropy-with-logits q (arg args 't) reduction: 'sum)))))
        (let-values (((outs grads) (am-function-call f `((x . ,big) (t . ,t)))))
          (let ((loss (car (values-of (arg outs 'loss))))
                (g (values-of (arg grads 'x))))
            (and (< (abs (- loss (* 2.0 (log 2.0)))) 1e-9)
                 (close? g (map (lambda (qv tv) (- (/ 1.0 (+ 1.0 (exp (- qv)))) tv))
                                '(50.0 -50.0 0.0 50.0 -50.0 0.0) '(1 0 1 1 0 0))))))))))

;;;; ============================================================
;;;; Argmax check
;;;; ============================================================

(define (host-correct logits classes n)
  (map (lambda (r c)
         (let* ((row (list-tabulate n (lambda (j) (list-ref logits (+ (* r n) j)))))
                (m (apply max row)))
           (if (= (list-ref row c) m) 1.0 0.0)))
       (iota (length classes)) classes))

(test-group "argmax check"
  (let* ((x (tensor-of '(5 4) 0.1 requires-grad?: #f))
         (expected (host-correct (values-of x) classes-a 4))
         (run (lambda (targets)
                (let ((f (make-am-function (lambda (args)
                                             `((c . ,(am-argmax-correct (arg args 'x) (arg args 't))))))))
                  (let-values (((outs grads) (am-function-call f `((x . ,x) (t . ,targets)))))
                    (values-of (arg outs 'c)))))))
    (test-assert "rows with distinct maxima: some right, some wrong"
      (and (memv 0.0 expected) (memv 1.0 expected)))
    (test "class indices" expected (run (constant-of classes-a '(5))))
    (test "one-hot targets" expected (run (one-hot classes-a 4)))
    (test "a tie counts as correct" '(1.0 1.0 0.0)
          (let ((f (make-am-function (lambda (args)
                                       `((c . ,(am-argmax-correct (arg args 'x) (arg args 't))))))))
            (let-values (((outs grads)
                          (am-function-call f `((x . ,(constant-of '(1 3 3  2 2 0  5 1 1) '(3 3)))
                                                (t . ,(constant-of '(2 0 1) '(3)))))))
              (values-of (arg outs 'c)))))))

(test-exit)
