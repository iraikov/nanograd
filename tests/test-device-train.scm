;;; test-device-train.scm
;;;
;;; Training state on a device (nanograd-device-train), run on the host
;;; device: each optimizer's update, clipping by the global norm, the EMA
;;; and per-parameter update scales, bit for bit against an element-wise
;;; transcription of the host code (each step in double precision,
;;; rounded as storing it in the parameter's dtype rounds it), and against
;;; nanograd's optimizers within rounding; donation of the state; copying
;;; the state to the host and back; and a device trainer of a compiled
;;; function against the same loop on host tensors.  Also the placed
;;; bindings that take existing device arrays and replace tree leaves.

(import scheme (chicken base) (chicken format))
(import test)
(import (only srfi-1 iota every list-tabulate fold take drop))
(import srfi-4)
(import (prefix array-morphisms-grad am:))
(import nanograd-autograd)
(import nanograd-spec)
(import (only nanograd-layer make-dense-spec make-sequential-spec make-tanh))
(import nanograd-optimizer)
(import (only nanograd-training clip-gradients-by-norm! compute-gradient-norm))
(import nanograd-array-morphisms)
(import nanograd-device-train)
(import (only array-morphisms-function ssa-function-stats))
(import (only array-morphisms-context make-morphism-context))
(import (only (chicken condition) handle-exceptions get-condition-property condition?))
(import (only (chicken string) substring-index))
(import array-morphisms-core)
(import (only array-morphisms-device-array host-device device-put device-get device-array?
              device-array-consumed? device-array-live? future-value array-future?))

;;;; ============================================================
;;;; Helpers
;;;; ============================================================

(define (round-to dt x)
  (if (eq? dt 'f32)
      (let ((v (make-f32vector 1))) (f32vector-set! v 0 x) (f32vector-ref v 0))
      x))

(define (vec dt xs) (if (eq? dt 'f32) (list->f32vector (map exact->inexact xs)) (list->f64vector (map exact->inexact xs))))
(define (vec->list v) (if (f32vector? v) (f32vector->list v) (f64vector->list v)))

(define (wave n seed) (list-tabulate n (lambda (i) (* 0.8 (sin (+ (* 1.37 i) seed))))))

(define (param dt shape seed)
  (make-base-tensor (vec dt (map (lambda (x) (round-to dt x)) (wave (apply * shape) seed))) shape dt #t))

(define (host-values da) (morph->list-flat (device-get da)))
(define (morph->list-flat m)
  (let ((v (morph->list m))) (if (pair? v) (flatten v) (list v))))
(define (flatten x) (if (pair? x) (append-map* flatten x) (list x)))
(define (append-map* f xs) (fold-right* (lambda (x acc) (append (f x) acc)) '() xs))
(define (fold-right* f init xs) (if (null? xs) init (f (car xs) (fold-right* f init (cdr xs)))))

(define (close? a b tol)
  (and (= (length a) (length b))
       (every (lambda (x y) (<= (abs (- x y)) (* tol (max 1.0 (abs x) (abs y))))) a b)))

(define (error-message thunk)
  (handle-exceptions exn
    (and (condition? exn) (get-condition-property exn 'exn 'message #f))
    (thunk)
    #f))

(define (error-message-contains? thunk text)
  (let ((m (error-message thunk)))
    (and (string? m) (substring-index text m) #t)))

;; Variables with two parameters of dtype dt, named a (3 x 4) and b (5).
(define (two-params dt)
  (make-vars (list (cons 'a (param dt '(3 4) 0.3)) (cons 'b (param dt '(5) 1.1))) '()))

(define (copy-into! xs v)
  (do ((i 0 (+ i 1)) (xs xs (cdr xs))) ((null? xs))
    (if (f32vector? v) (f32vector-set! v i (car xs)) (f64vector-set! v i (car xs)))))

;; The gradient of leaf k at step s: a fixed wave, large enough at some
;; steps for clipping to act.
(define (grad-values n k s) (map (lambda (x) (* (+ 1.0 (* 2.0 s)) x)) (wave n (+ (* 0.7 k) (* 0.31 s)))))

;;;; ============================================================
;;;; The transcription of the host code
;;;; ============================================================

;; One update of the parameters ps (lists of numbers), with gradients gs,
;; states sts (per parameter, a list of state lists) and emas, in dtype
;; dt, for the rule (an alist from optimizer-update-rule) at step t with
;; learning rate lr.  Returns (values ps sts emas norm).
(define (ref-update rule dt ps gs sts emas t lr max-norm decay factors)
  (let* ((r (lambda (x) (round-to dt x)))
         (get (lambda (k d) (let ((e (assq k rule))) (if e (cdr e) d))))
         (kind (get 'kind #f))
         (wd (exact->inexact (get 'weight-decay 0.0)))
         (norm (sqrt (fold (lambda (g acc) (fold (lambda (x a) (+ a (* x x))) acc g)) 0.0 gs)))
         (scale (and max-norm (> norm max-norm) (/ max-norm norm)))
         (gs (if scale (map (lambda (g) (map (lambda (x) (r (* x scale))) g)) gs) gs)))
    (let loop ((ps ps) (gs gs) (sts sts) (emas emas) (factors factors) (pa '()) (sa '()) (ea '()))
      (if (null? ps)
          (values (reverse pa) (reverse sa) (reverse ea) norm)
          (let-values
              (((p-new st-new)
                (case kind
                  ((adam)
                   (let* ((b1 (get 'beta1 0.9)) (b2 (get 'beta2 0.999)) (eps (get 'epsilon 1e-8))
                          (dec? (get 'decoupled-weight-decay #f))
                          (bc1 (- 1.0 (expt b1 t))) (bc2 (- 1.0 (expt b2 t))))
                     (let el ((p (car ps)) (g (car gs)) (m (car (car sts))) (v (cadr (car sts)))
                              (po '()) (mo '()) (vo '()))
                       (if (null? p)
                           (values (reverse po) (list (reverse mo) (reverse vo)))
                           (let* ((gi (if (and (> wd 0) (not dec?)) (r (+ (car g) (* wd (car p)))) (car g)))
                                  (pi (if (and (> wd 0) dec?) (r (* (- 1.0 (* lr wd)) (car p))) (car p)))
                                  (m1 (r (* b1 (car m)))) (m2 (r (+ m1 (* (- 1.0 b1) gi))))
                                  (v1 (r (* b2 (car v)))) (v2 (r (+ v1 (* (* (- 1.0 b2) gi) gi))))
                                  (p2 (r (- pi (/ (* lr (/ m2 bc1)) (+ (sqrt (/ v2 bc2)) eps))))))
                             (el (cdr p) (cdr g) (cdr m) (cdr v) (cons p2 po) (cons m2 mo) (cons v2 vo)))))))
                  ((sgd)
                   (let ((mom (get 'momentum 0.0)) (nest (get 'nesterov #f)))
                     (let el ((p (car ps)) (g (car gs)) (v (if (> mom 0) (car (car sts)) (car ps)))
                              (po '()) (vo '()))
                       (if (null? p)
                           (values (reverse po) (if (> mom 0) (list (reverse vo)) '()))
                           (let* ((gi (if (> wd 0) (r (+ (car g) (* wd (car p)))) (car g))))
                             (if (> mom 0)
                                 (let* ((v1 (r (* mom (car v)))) (v2 (r (+ v1 gi)))
                                        (x (if nest (r (+ (r (* mom v2)) gi)) v2)))
                                   (el (cdr p) (cdr g) (cdr v) (cons (r (- (car p) (* lr x))) po) (cons v2 vo)))
                                 (el (cdr p) (cdr g) (cdr v) (cons (r (- (car p) (* lr gi))) po) vo)))))))
                  ((rmsprop)
                   (let ((a (get 'alpha 0.99)) (eps (get 'epsilon 1e-8)) (mom (get 'momentum 0.0)))
                     (let el ((p (car ps)) (g (car gs)) (v (car (car sts)))
                              (b (if (> mom 0) (cadr (car sts)) (car ps))) (po '()) (vo '()) (bo '()))
                       (if (null? p)
                           (values (reverse po) (if (> mom 0) (list (reverse vo) (reverse bo)) (list (reverse vo))))
                           (let* ((gi (if (> wd 0) (r (+ (car g) (* wd (car p)))) (car g)))
                                  (v1 (r (* a (car v)))) (v2 (r (+ v1 (* (- 1.0 a) gi gi))))
                                  (step (/ (* lr gi) (+ (sqrt v2) eps))))
                             (if (> mom 0)
                                 (let ((bn (+ (* mom (car b)) step)))
                                   (el (cdr p) (cdr g) (cdr v) (cdr b) (cons (r (- (car p) bn)) po) (cons v2 vo)
                                       (cons (r bn) bo)))
                                 (el (cdr p) (cdr g) (cdr v) (cdr b) (cons (r (- (car p) step)) po) (cons v2 vo)
                                     bo))))))))))
            (let* ((f (car factors))
                   (p-scaled (if (= f 1.0) p-new (map (lambda (b a) (r (+ b (* f (- a b))))) (car ps) p-new)))
                   (e-new (and (pair? emas) (car emas)
                               (map (lambda (e p) (r (+ (* decay e) (* (- 1.0 decay) p)))) (car emas) p-scaled))))
              (loop (cdr ps) (cdr gs) (cdr sts) (if (pair? emas) (cdr emas) '()) (cdr factors)
                    (cons p-scaled pa) (cons st-new sa) (cons e-new ea))))))))

;;;; ============================================================
;;;; Updates against the transcription
;;;; ============================================================

;; Runs `steps` updates of a state made by (make-opt params) with the
;; given keys, and the same with the transcription; returns #t when the
;; parameters, states, EMA and norms agree bit for bit at every step.
(define (agrees? dt make-opt steps #!key (max-grad-norm #f) (ema-decay #f) (scales '()) (lr-of #f))
  (let* ((vars (two-params dt))
         (leaves (tree-leaves (vars-params vars)))
         (opt (make-opt leaves))
         (rule (optimizer-update-rule opt))
         (names '(vars/params/a vars/params/b))
         (st (make-device-train-state (host-device) `((vars . ,vars)) opt
                                      max-grad-norm: max-grad-norm grad-norm: #t ema-decay: ema-decay
                                      learning-rate-scales: scales))
         (nstate (length (cdr (assq 'state rule)))))
    (let loop ((s 1)
               (ps (map (lambda (t) (vec->list (tensor-data t))) leaves))
               (sts (map (lambda (t) (map (lambda (k) (map (lambda (x) 0.0) (vec->list (tensor-data t))))
                                          (iota nstate)))
                         leaves))
               (emas (and ema-decay (map (lambda (t) (vec->list (tensor-data t))) leaves)))
               (ok #t))
      (if (> s steps)
          ok
          (let* ((gs (map (lambda (t k) (map (lambda (x) (round-to dt x))
                                             (grad-values (length (vec->list (tensor-data t))) k s)))
                          leaves '(0 1)))
                 (grads (map (lambda (n t g) (cons n (device-put (make-morphism (vec dt g) (tensor-shape t) dt)
                                                                  (host-device))))
                             names leaves gs))
                 (lr (if lr-of (lr-of s) (get-learning-rate opt)))
                 (norm-future (device-train-update! st grads learning-rate: lr)))
            (let-values (((ps2 sts2 emas2 norm)
                          (ref-update rule dt ps gs sts (or emas '()) s lr max-grad-norm ema-decay
                                      (map (lambda (n) (find-scale scales n)) names))))
              (let* ((arrays (device-train-arrays st))
                     (dev-ps (map (lambda (n) (host-values (cdr (assq n arrays)))) names))
                     (dev-norm (car (morph->list-flat (future-value norm-future))))
                     (dev-ema (and ema-decay
                                   (map (lambda (n) (host-values (cdr (assq n (device-train-ema-arrays st))))) names)))
                     (same-p (equal? dev-ps ps2))
                     (same-ema (or (not ema-decay) (equal? dev-ema emas2)))
                     (same-norm (close? (list dev-norm) (list norm) 1e-14)))
                (unless (and same-p same-ema same-norm)
                  (printf "  step ~a: parameters ~a, EMA ~a, norm ~a (device ~a, reference ~a)~%"
                          s same-p same-ema same-norm dev-norm norm))
                (loop (+ s 1) ps2 sts2 emas2 (and ok same-p same-ema same-norm)))))))))

(define (find-scale scales name)
  (let* ((path (let* ((s (symbol->string name))) (substring s 5 (string-length s))))
         (hit (find* (lambda (e) (and (<= (string-length (car e)) (string-length path))
                                      (string=? (car e) (substring path 0 (string-length (car e))))))
                     scales)))
    (if hit (exact->inexact (cadr hit)) 1.0)))
(define (find* p xs) (cond ((null? xs) #f) ((p (car xs)) (car xs)) (else (find* p (cdr xs)))))

(test-group "updates against the transcription, bit for bit"
  (for-each
   (lambda (dt)
     (test-assert (sprintf "~a Adam" dt) (agrees? dt (lambda (ps) (make-adam ps learning-rate: 0.01)) 4))
     (test-assert (sprintf "~a Adam with L2 weight decay" dt)
       (agrees? dt (lambda (ps) (make-adam ps learning-rate: 0.01 weight-decay: 0.05)) 4))
     (test-assert (sprintf "~a AdamW" dt)
       (agrees? dt (lambda (ps) (make-adamw ps learning-rate: 0.01 beta2: 0.95 weight-decay: 1.0)) 4))
     (test-assert (sprintf "~a AdamW, a learning rate per step" dt)
       (agrees? dt (lambda (ps) (make-adamw ps learning-rate: 0.01 weight-decay: 0.1)) 4
                lr-of: (lambda (s) (* 0.003 s))))
     (test-assert (sprintf "~a SGD" dt) (agrees? dt (lambda (ps) (make-sgd ps learning-rate: 0.05)) 3))
     (test-assert (sprintf "~a SGD with momentum and weight decay" dt)
       (agrees? dt (lambda (ps) (make-sgd ps learning-rate: 0.05 momentum: 0.9 weight-decay: 0.01)) 3))
     (test-assert (sprintf "~a SGD with Nesterov momentum" dt)
       (agrees? dt (lambda (ps) (make-sgd ps learning-rate: 0.05 momentum: 0.9 nesterov: #t)) 3))
     (test-assert (sprintf "~a RMSprop" dt) (agrees? dt (lambda (ps) (make-rmsprop ps learning-rate: 0.01)) 3))
     (test-assert (sprintf "~a RMSprop with momentum and weight decay" dt)
       (agrees? dt (lambda (ps) (make-rmsprop ps learning-rate: 0.01 momentum: 0.5 weight-decay: 0.01)) 3))
     (test-assert (sprintf "~a AdamW, clipping at 1.0 (acts from the first step)" dt)
       (agrees? dt (lambda (ps) (make-adamw ps learning-rate: 0.01)) 4 max-grad-norm: 1.0))
     (test-assert (sprintf "~a AdamW, clipping at 100 (never acts)" dt)
       (agrees? dt (lambda (ps) (make-adamw ps learning-rate: 0.01)) 3 max-grad-norm: 100.0))
     (test-assert (sprintf "~a AdamW, clipping and an EMA" dt)
       (agrees? dt (lambda (ps) (make-adamw ps learning-rate: 0.01 weight-decay: 0.1)) 4
                max-grad-norm: 1.0 ema-decay: 0.9))
     (test-assert (sprintf "~a AdamW, update scales (b frozen, a doubled)" dt)
       (agrees? dt (lambda (ps) (make-adamw ps learning-rate: 0.01 weight-decay: 0.1)) 3
                scales: '(("params/b" 0) ("params/a" 2)) ema-decay: 0.99)))
   '(f64 f32)))

;;;; ============================================================
;;;; Against nanograd's optimizers
;;;; ============================================================

;; Runs `steps` updates on the device and with the host optimizer
;; (clip-gradients-by-norm!, then step!) over two copies of the same
;; parameters; returns the largest relative difference of the parameters.
(define (host-difference dt make-opt steps max-norm)
  (let* ((dvars (two-params dt)) (hvars (two-params dt))
         (dleaves (tree-leaves (vars-params dvars))) (hleaves (tree-leaves (vars-params hvars)))
         (dopt (make-opt dleaves)) (hopt (make-opt hleaves))
         (st (make-device-train-state (host-device) `((vars . ,dvars)) dopt max-grad-norm: max-norm)))
    (do ((s 1 (+ s 1))) ((> s steps))
      (let ((gs (map (lambda (t k) (map (lambda (x) (round-to dt x))
                                        (grad-values (length (vec->list (tensor-data t))) k s)))
                     hleaves '(0 1))))
        (for-each (lambda (t g) (set-grad! t (vec dt g))) hleaves gs)
        (when max-norm (clip-gradients-by-norm! hleaves max-norm))
        (step! hopt)
        (device-train-update!
         st (map (lambda (n t g) (cons n (device-put (make-morphism (vec dt g) (tensor-shape t) dt) (host-device))))
                 '(vars/params/a vars/params/b) dleaves gs))))
    (device-train-sync! st)
    (fold max 0.0
          (map (lambda (d h) (fold max 0.0 (map (lambda (x y) (/ (abs (- x y)) (max 1.0 (abs y))))
                                                (vec->list (tensor-data d)) (vec->list (tensor-data h)))))
               dleaves hleaves))))

(test-group "against nanograd's optimizers"
  (test-assert "f64 AdamW with clipping: within 1e-14"
    (< (host-difference 'f64 (lambda (ps) (make-adamw ps learning-rate: 0.01 weight-decay: 0.1)) 5 1.0) 1e-14))
  (test-assert "f64 SGD with momentum: within 1e-14"
    (< (host-difference 'f64 (lambda (ps) (make-sgd ps learning-rate: 0.05 momentum: 0.9)) 5 #f) 1e-14))
  (test-assert "f64 RMSprop: within 1e-14"
    (< (host-difference 'f64 (lambda (ps) (make-rmsprop ps learning-rate: 0.01)) 5 #f) 1e-14))
  (test-assert "f32 Adam: within 1e-6"
    (< (host-difference 'f32 (lambda (ps) (make-adam ps learning-rate: 0.01)) 5 #f) 1e-6)))

;;;; ============================================================
;;;; Donation, copying out and loading
;;;; ============================================================

(test-group "donation, sync and load"
  (let* ((vars (two-params 'f64))
         (leaves (tree-leaves (vars-params vars)))
         (opt (make-adamw leaves learning-rate: 0.01))
         (st (make-device-train-state (host-device) `((vars . ,vars)) opt ema-decay: 0.5))
         (before (cdr (assq 'vars/params/a (device-train-arrays st))))
         (ema-before (cdr (assq 'vars/params/a (device-train-ema-arrays st))))
         (grads (lambda (s) (map (lambda (n t) (cons n (device-put (make-morphism (vec 'f64 (grad-values (length (vec->list (tensor-data t))) 0 s))
                                                                                   (tensor-shape t) 'f64)
                                                                    (host-device))))
                                 '(vars/params/a vars/params/b) leaves)))
         (a0 (vec->list (tensor-data (car leaves)))))
    (test "trained leaves by flat name" '(vars/params/a vars/params/b) (device-train-trained-names st))
    (test-assert "the EMA starts as a copy of the parameters"
      (equal? (host-values ema-before) a0))
    (device-train-update! st (grads 1))
    (test-assert "the old parameter and EMA arrays are consumed, the new ones live"
      (and (device-array-consumed? before) (device-array-consumed? ema-before)
           (device-array-live? (cdr (assq 'vars/params/a (device-train-arrays st))))))
    (test-assert "the host tensors are not changed by an update"
      (equal? (vec->list (tensor-data (car leaves))) a0))
    (device-train-update! st (grads 2))
    (test "two updates counted" 2 (device-train-step-count st))
    (device-train-sync! st)
    (test-assert "sync copies the parameters into the tensors"
      (equal? (vec->list (tensor-data (car leaves)))
              (host-values (cdr (assq 'vars/params/a (device-train-arrays st))))))
    (test "sync sets the optimizer's step count" 2 (cdr (assq 'step (optimizer-state opt))))
    (test-assert "sync copies the moments into the optimizer's buffers"
      (not (every zero? (vec->list (cdr (assq 'm (car (optimizer-buffers opt))))))))
    (test-assert "the EMA is read by device-train-ema-get"
      (equal? (morph->list-flat (cdr (assq 'vars/params/a (device-train-ema-get st))))
              (host-values (cdr (assq 'vars/params/a (device-train-ema-arrays st))))))
    ;; A host step continues from the synced state as the device would.
    (let ((t (car leaves)))
      (f64vector-set! (tensor-data t) 0 7.0)
      (device-train-load! st)
      (test "load copies changed tensors to the device" 7.0
            (car (host-values (cdr (assq 'vars/params/a (device-train-arrays st))))))
      (test "load keeps the step count of the optimizer" 2 (device-train-step-count st)))))

(test-group "a host step continues from the synced state"
  (let* ((gs (lambda (leaves s) (map (lambda (t k) (grad-values (length (vec->list (tensor-data t))) k s)) leaves '(0 1))))
         (put (lambda (leaves g) (map (lambda (n t g) (cons n (device-put (make-morphism (vec 'f64 g) (tensor-shape t) 'f64) (host-device))))
                                      '(vars/params/a vars/params/b) leaves g)))
         (v1 (two-params 'f64)) (l1 (tree-leaves (vars-params v1)))
         (o1 (make-adamw l1 learning-rate: 0.01 weight-decay: 0.1))
         (s1 (make-device-train-state (host-device) `((vars . ,v1)) o1))
         (v2 (two-params 'f64)) (l2 (tree-leaves (vars-params v2)))
         (o2 (make-adamw l2 learning-rate: 0.01 weight-decay: 0.1))
         (s2 (make-device-train-state (host-device) `((vars . ,v2)) o2)))
    (for-each (lambda (s) (device-train-update! s1 (put l1 (gs l1 s)))) '(1 2 3))
    (device-train-sync! s1)
    (for-each (lambda (s) (device-train-update! s2 (put l2 (gs l2 s)))) '(1 2))
    (device-train-sync! s2)
    (for-each (lambda (t g) (set-grad! t (vec 'f64 g))) l2 (gs l2 3))
    (step! o2)
    (test-assert "two device updates, sync and a host step equal three device updates (1e-14)"
      (every (lambda (a b) (close? (vec->list (tensor-data a)) (vec->list (tensor-data b)) 1e-14)) l1 l2))))

(define (put-grads leaves s)
  (map (lambda (n t k)
         (cons n (device-put (make-morphism (vec 'f64 (grad-values (length (vec->list (tensor-data t))) k s))
                                            (tensor-shape t) 'f64)
                             (host-device))))
       '(vars/params/a vars/params/b) leaves '(0 1)))

(test-group "an EMA decay for one update"
  (let* ((vars (two-params 'f64)) (leaves (tree-leaves (vars-params vars)))
         (st (make-device-train-state (host-device) `((vars . ,vars)) (make-adamw leaves learning-rate: 0.01)
                                      ema-decay: 0.9))
         (ema (lambda () (host-values (cdr (assq 'vars/params/a (device-train-ema-arrays st))))))
         (par (lambda () (host-values (cdr (assq 'vars/params/a (device-train-arrays st))))))
         (blend (lambda (d e p) (map (lambda (e p) (+ (* d e) (* (- 1.0 d) p))) e p)))
         (e0 (ema)))
    (device-train-update! st (put-grads leaves 1) ema-decay: 0.5)
    (let ((e1 (ema)) (p1 (par)))
      (test-assert "the given decay is used for that update" (equal? e1 (blend 0.5 e0 p1)))
      (device-train-update! st (put-grads leaves 2))
      (test-assert "the next update uses the state's decay again" (equal? (ema) (blend 0.9 e1 (par))))))
  (let* ((vars (two-params 'f64)) (leaves (tree-leaves (vars-params vars)))
         (st (make-device-train-state (host-device) `((vars . ,vars)) (make-adamw leaves))))
    (test-assert "a decay given to a state without an EMA is refused"
      (let ((m (error-message (lambda () (device-train-update! st (put-grads leaves 1) ema-decay: 0.5)))))
        (and m (substring-index "keeps no EMA" m))))))

(test-group "update scales match the path inside the trainable part"
  (for-each
   (lambda (prefix)
     (let* ((vars (two-params 'f64)) (leaves (tree-leaves (vars-params vars)))
            (b0 (vec->list (tensor-data (cadr leaves))))
            (a0 (vec->list (tensor-data (car leaves))))
            (st (make-device-train-state (host-device) `((vars . ,vars)) (make-adamw leaves learning-rate: 0.01)
                                         learning-rate-scales: `((,prefix 0)))))
       (device-train-update! st (put-grads leaves 1))
       (test-assert (sprintf "prefix ~s freezes b and leaves a free" prefix)
         (and (equal? (host-values (cdr (assq 'vars/params/b (device-train-arrays st)))) b0)
              (not (equal? (host-values (cdr (assq 'vars/params/a (device-train-arrays st)))) a0))))))
   '("b" "params/b" "vars/params/b")))

(test-group "on the host, the update keeps the usual fusion policy"
  (let* ((vars (two-params 'f64)) (leaves (tree-leaves (vars-params vars)))
         (st (make-device-train-state (host-device) `((vars . ,vars)) (make-adamw leaves))))
    (device-train-update! st (put-grads leaves 1))
    (device-train-update! st (put-grads leaves 2))
    (let ((fused (assq 'fused (cdr (assq 'plan (car (ssa-function-stats (device-train-update-function st))))))))
      (test "no fused step runs on the host executors" 0 (cdr (assq 'host (cdr fused)))))))

(test-group "messages"
  (let* ((vars (two-params 'f64))
         (leaves (tree-leaves (vars-params vars)))
         (other (make-adam (list (car leaves)))))
    (test-assert "an optimizer that does not update a parameter is named in the error"
      (let ((m (error-message (lambda () (make-device-train-state (host-device) `((vars . ,vars)) other)))))
        (and m (substring-index "does not update the parameter vars/params/b" m))))
    (test-assert "a missing gradient is named"
      (let* ((st (make-device-train-state (host-device) `((vars . ,vars)) (make-adam leaves)))
             (m (error-message (lambda () (device-train-update! st '())))))
        (and m (substring-index "no gradient for vars/params/a, vars/params/b" m))))))

;;;; ============================================================
;;;; Placed bindings over existing device arrays
;;;; ============================================================

(define net-spec
  (make-sequential-spec (list (make-dense-spec 3 5 activation: (make-tanh) dtype: 'f64 name: 'l0)
                              (make-dense-spec 5 2 dtype: 'f64 name: 'l1))
                        name: 'net))

(define (lazy-dense params layer x)
  (let ((w (lazy-tensor-morph-variable (tree-ref params (list layer 'weight))))
        (b (lazy-tensor-morph-variable (tree-ref params (list layer 'bias)))))
    (am:var+ (am:var-matmul x (am:var-transpose w '(1 0))) b)))

(define (net-build args)
  (let* ((params (vars-params (cdr (assq 'vars args))))
         (x (lazy-tensor-morph-variable (cdr (assq 'x args))))
         (y (lazy-dense params 'l1 (am:var-tanh (lazy-dense params 'l0 x))))
         (d (am:var- y (lazy-tensor-morph-variable (cdr (assq 'target args))))))
    `((loss . ,(get-or-make-lazy (am:var-mean (am:var* d d))))
      (y . ,(get-or-make-lazy y)))))

(define (input-tensor rows cols offset)
  (make-base-tensor (list->f64vector (list-tabulate (* rows cols) (lambda (i) (+ offset (sin (* 0.9 (+ i 1)))))))
                    (list rows cols) 'f64 #f))

(test-group "placed bindings: existing device arrays, leaves replaced"
  (let* ((f (make-am-function net-build wrt: '(vars) scalar-output: 'loss))
         (vars (layer-init net-spec rng: (make-rng 4)))
         (x (input-tensor 4 3 0.1)) (target (input-tensor 4 2 -0.2))
         (w-name 'vars/params/l0/weight)
         (w-host (tree-ref (vars-params vars) '(l0 weight)))
         (w-da (device-put (make-morphism (tensor-data w-host) (tensor-shape w-host) 'f64) (host-device)))
         (placed (am-function-place f `((vars . ,vars) (x . ,x) (target . ,target)) (host-device)
                                    arrays: `((,w-name . ,w-da)))))
    (test-assert "a leaf given in arrays: is used as it is"
      (eq? w-da (cdr (assq w-name (am-function-placed-arrays placed)))))
    (test-assert "arrays: with a name that is no leaf is refused by name"
      (let ((m (error-message (lambda () (am-function-place f `((vars . ,vars) (x . ,x) (target . ,target)) (host-device)
                                                            arrays: `((vars/params/l9/weight . ,w-da)))))))
        (and m (substring-index "vars/params/l9/weight is not the flat name of a leaf" m))))
    (let* ((w2 (map (lambda (v) (* 0.5 v)) (vec->list (tensor-data w-host))))
           (w2-da (device-put (make-morphism (vec 'f64 w2) (tensor-shape w-host) 'f64) (host-device))))
      (let-values (((outs grads c) (am-function-call/async f placed fetch: '(loss) replace: `((,w-name . ,w2-da)))))
        (let ((w-saved (vec->list (tensor-data w-host))))
          (copy-into! w2 (tensor-data w-host))
          (let-values (((ref-outs ref-grads) (am-function-call f `((vars . ,vars) (x . ,x) (target . ,target)) copy?: #t)))
            (test-assert "a tree leaf replaced by its flat name gives the outputs of the changed tensor"
              (equal? (morph->list-flat (future-value (cdr (assq 'loss outs))))
                      (vec->list (tensor-data (cdr (assq 'loss ref-outs))))))
            (copy-into! w-saved (tensor-data w-host))))))
    (test-assert "replace: a whole tree is refused, naming a leaf"
      (let ((m (error-message (lambda () (am-function-call/async f placed replace: `((vars . ,vars)))))))
        (and m (substring-index "replace its leaves by their flat names" m))))))

;;;; ============================================================
;;;; A device trainer against the host loop
;;;; ============================================================

(test-group "a device trainer of a compiled function"
  (let* ((f (make-am-function net-build wrt: '(vars) scalar-output: 'loss))
         (dvars (layer-init net-spec rng: (make-rng 5)))
         (hvars (layer-init net-spec rng: (make-rng 5)))
         (dopt (make-adamw (tree-leaves (vars-params dvars)) learning-rate: 0.02 weight-decay: 0.1))
         (hopt (make-adamw (tree-leaves (vars-params hvars)) learning-rate: 0.02 weight-decay: 0.1))
         (tr (make-am-device-trainer f `((vars . ,dvars)) dopt (host-device) max-grad-norm: 0.5))
         (batches (map (lambda (k) `((x . ,(input-tensor 4 3 (* 0.2 k))) (target . ,(input-tensor 4 2 (* -0.1 k)))))
                       (iota 5))))
    (let loop ((bs batches) (dev-losses '()) (host-losses '()) (norms '()) (host-norms '()))
      (if (null? bs)
          (begin
            (am-device-trainer-sync! tr)
            (test-assert "losses agree with the host loop within 1e-12"
              (close? (map (lambda (l) (car (morph->list-flat (future-value l)))) (reverse dev-losses))
                      (reverse host-losses) 1e-12))
            (test-assert "gradient norms agree with the host loop within 1e-12"
              (close? (map (lambda (n) (car (morph->list-flat (future-value n)))) (reverse norms))
                      (reverse host-norms) 1e-12))
            (test-assert "parameters after sync agree with the host loop within 1e-12"
              (every (lambda (d h) (close? (vec->list (tensor-data d)) (vec->list (tensor-data h)) 1e-12))
                     (tree-leaves (vars-params dvars)) (tree-leaves (vars-params hvars))))
            (test "one specialization of the step function" 1
                  (length (am-function-specializations (am-device-trainer-step-function tr))))
            (test-assert "the step function is not the function given"
              (not (eq? f (am-device-trainer-step-function tr)))))
          (let-values (((outs norm) (am-device-trainer-step! tr (car bs))))
            (test-assert "the step returns the loss as a future and nothing else"
              (and (= 1 (length outs)) (array-future? (cdr (assq 'loss outs)))))
            (let-values (((houts hgrads) (am-function-call f (cons `(vars . ,hvars) (car bs)) install-grads?: #t copy?: #t)))
              (let ((hn (clip-gradients-by-norm! (tree-leaves (vars-params hvars)) 0.5)))
                (step! hopt)
                (loop (cdr bs) (cons (cdr (assq 'loss outs)) dev-losses)
                      (cons (car (vec->list (tensor-data (cdr (assq 'loss houts))))) host-losses)
                      (cons norm norms) (cons hn host-norms)))))))))

;;;; ============================================================
;;;; A function traced on its arguments
;;;; ============================================================

(test-group "a device trainer of a function traced on its arguments"
  (let* ((f (make-am-function net-build wrt: '(vars) scalar-output: 'loss trace-with-arguments?: #t))
         (g (make-am-function net-build wrt: '(vars) scalar-output: 'loss))
         (dvars (layer-init net-spec rng: (make-rng 6)))
         (hvars (layer-init net-spec rng: (make-rng 6)))
         (dopt (make-adamw (tree-leaves (vars-params dvars)) learning-rate: 0.02 weight-decay: 0.1))
         (hopt (make-adamw (tree-leaves (vars-params hvars)) learning-rate: 0.02 weight-decay: 0.1))
         (tr (make-am-device-trainer f `((vars . ,dvars)) dopt (host-device)))
         (batch (lambda (rows k) `((x . ,(input-tensor rows 3 (* 0.2 k))) (target . ,(input-tensor rows 2 (* -0.1 k))))))
         (batches (map batch '(4 4 2 4 2) (iota 5))))
    (test "am-function-trace-with-arguments? tells the two functions apart" '(#t #f)
          (list (am-function-trace-with-arguments? f) (am-function-trace-with-arguments? g)))
    (let ((placed (am-function-place f (cons `(vars . ,hvars) (car batches)) (host-device))))
      (test "am-function-specialized? is false before the first call" #f (am-function-specialized? f placed))
      (am-function-call/async f placed)
      (test "and true after it" #t (am-function-specialized? f placed))
      (test "a replaced batch of other shapes has no specialization yet" #f
            (am-function-specialized? f placed replace: (list (cons 'x (input-tensor 2 3 0.0))
                                                               (cons 'target (input-tensor 2 2 0.0)))))
      (test-assert "bindings placed for another function are refused by name"
        (error-message-contains? (lambda () (am-function-specialized? g placed))
                                 "the bindings were not placed for this compiled function")))
    (am-function-forget! f)
    (let loop ((bs batches) (dev-losses '()) (host-losses '()))
      (if (null? bs)
          (begin
            (am-device-trainer-sync! tr)
            (test-assert "losses agree with the host loop within 1e-12, through two batch sizes"
              (close? (map (lambda (l) (car (morph->list-flat (future-value l)))) (reverse dev-losses))
                      (reverse host-losses) 1e-12))
            (test-assert "parameters after sync agree with the host loop within 1e-12"
              (every (lambda (d h) (close? (vec->list (tensor-data d)) (vec->list (tensor-data h)) 1e-12))
                     (tree-leaves (vars-params dvars)) (tree-leaves (vars-params hvars))))
            (test "a specialization per batch size" 2
                  (length (am-function-specializations (am-device-trainer-step-function tr)))))
          (let-values (((outs norm) (am-device-trainer-step! tr (car bs))))
            (let-values (((houts hgrads) (am-function-call g (cons `(vars . ,hvars) (car bs)) install-grads?: #t copy?: #t)))
              (step! hopt)
              (loop (cdr bs) (cons (cdr (assq 'loss outs)) dev-losses)
                    (cons (car (vec->list (tensor-data (cdr (assq 'loss houts))))) host-losses))))))))

;;;; ============================================================
;;;; The update inside the step
;;;; ============================================================

;; Trains a fresh copy of the network for the batches with the update
;; inside the step (fused #t) or as a separate call, and returns the
;; losses, the norms (#f for a step that returned none), the parameters,
;; the EMA and the optimizer buffers, all as lists of numbers.
(define (train-run make-opt fused #!key (max-grad-norm #f) (grad-norm #f) (ema-decay #f) (scales '())
                   (trace? #f))
  (let* ((f (make-am-function net-build wrt: '(vars) scalar-output: 'loss trace-with-arguments?: trace?))
         (vars (layer-init net-spec rng: (make-rng 7)))
         (opt (make-opt (tree-leaves (vars-params vars))))
         (tr (make-am-device-trainer f `((vars . ,vars)) opt (host-device) fused-update: fused
                                     max-grad-norm: max-grad-norm grad-norm: grad-norm ema-decay: ema-decay
                                     learning-rate-scales: scales))
         (rows '(4 4 2 4))
         (results (map (lambda (r k)
                         (let-values (((outs norm)
                                       (am-device-trainer-step!
                                        tr `((x . ,(input-tensor r 3 (* 0.2 k))) (target . ,(input-tensor r 2 (* -0.1 k))))
                                        learning-rate: (* 0.01 (+ k 1)))))
                           (cons (cdr (assq 'loss outs)) norm)))
                       rows (iota (length rows))))
         (st (am-device-trainer-state tr)))
    (list (map (lambda (r) (morph->list-flat (future-value (car r)))) results)
          (map (lambda (r) (and (cdr r) (morph->list-flat (future-value (cdr r))))) results)
          (map (lambda (a) (host-values (cdr a))) (device-train-arrays st))
          (map (lambda (e) (morph->list-flat (cdr e))) (device-train-ema-get st))
          (begin (am-device-trainer-sync! tr)
                 (map (lambda (b) (map (lambda (e) (vec->list (cdr e))) b)) (optimizer-buffers opt))))))

(test-group "the update inside the step gives the separate update's results, bit for bit"
  (for-each
   (lambda (c)
     (let ((name (car c)) (make-opt (cadr c)) (keys (cddr c)))
       (test (sprintf "~a: losses, norms, parameters, EMA and state" name)
             (apply train-run make-opt #f keys)
             (apply train-run make-opt #t keys))))
   (list (list "AdamW, clipping, EMA, scales"
               (lambda (ps) (make-adamw ps learning-rate: 0.02 weight-decay: 0.1))
               max-grad-norm: 0.5 ema-decay: 0.9 scales: '(("l1/" 0.5)))
         (list "Adam with decay" (lambda (ps) (make-adam ps learning-rate: 0.02 weight-decay: 0.01)))
         (list "SGD, Nesterov, decay"
               (lambda (ps) (make-sgd ps learning-rate: 0.05 momentum: 0.9 nesterov: #t weight-decay: 0.01))
               max-grad-norm: 0.3)
         (list "RMSprop with momentum"
               (lambda (ps) (make-rmsprop ps learning-rate: 0.01 momentum: 0.5)))
         (list "AdamW, traced on its arguments"
               (lambda (ps) (make-adamw ps learning-rate: 0.02 weight-decay: 0.1))
               ema-decay: 0.9 trace?: #t))))

(test-group "the norm only with clipping or grad-norm:"
  (let ((make-opt (lambda (ps) (make-adamw ps learning-rate: 0.02 weight-decay: 0.1))))
    (for-each
     (lambda (fused)
       (let ((label (if fused "the update inside the step" "a separate update"))
             (without (train-run make-opt fused ema-decay: 0.9))
             (with (train-run make-opt fused grad-norm: #t ema-decay: 0.9)))
         (test (sprintf "~a: no norm without them" label) '(#f #f #f #f) (cadr without))
         (test-assert (sprintf "~a: a norm at each step with grad-norm: #t" label) (every pair? (cadr with)))
         (test (sprintf "~a: the same losses, parameters, EMA and state either way" label)
               (cons (car with) (cddr with))
               (cons (car without) (cddr without)))))
     '(#f #t))
    (test-assert "clipping alone returns the norm"
      (every pair? (cadr (train-run make-opt #t max-grad-norm: 0.5))))))

(test-group "a step function placed by the training state"
  (let* ((f (make-am-function net-build wrt: '(vars) scalar-output: 'loss name: 'net-step))
         (vars (layer-init net-spec rng: (make-rng 8)))
         (opt (make-adam (tree-leaves (vars-params vars)) learning-rate: 0.01))
         (st (make-device-train-state (host-device) `((vars . ,vars)) opt ema-decay: 0.9))
         (batch `((x . ,(input-tensor 4 3 0.1)) (target . ,(input-tensor 4 2 -0.2))))
         (placed (device-train-place st f (cons `(vars . ,vars) batch)))
         (old (cdr (car (device-train-arrays st)))))
    (let-values (((outs norm completion) (device-train-step/async! st placed fetch: '(loss))))
      (test "the outputs are the function's own" '(loss y) (map car outs))
      (test "without clipping or grad-norm:, no norm" #f norm)
      (test-assert "the parameters' old device arrays were consumed" (not (device-array-live? old)))
      (test "the step count advances" 1 (device-train-step-count st))
      (test "the function given has no specialization of its own" 0 (length (am-function-specializations f)))
      (test-assert "bindings placed for the function itself are refused"
        (error-message-contains?
         (lambda () (device-train-step/async! st (am-function-place f (cons `(vars . ,vars) batch) (host-device))))
         "not placed by device-train-place")))
    (test-assert "a function with a context of its own cannot take an update"
      (error-message-contains?
       (lambda () (am-function-with-update (make-am-function net-build wrt: '(vars) scalar-output: 'loss
                                                             context: (make-morphism-context) name: 'own)
                                           (lambda (args grads) '())))
       "own runs in a context of its own"))))

;;;; ============================================================
;;;; Row gather
;;;; ============================================================

(test-group "a row gather selects rows of device arrays on their device"
  (let* ((gather (make-device-row-gather '(a b)))
         (a-host (make-morphism (list->f64vector (map exact->inexact (iota 24))) '(4 3 2) 'f64))
         (b-host (make-morphism (list->f32vector (map (lambda (i) (* 0.5 i)) (iota 4))) '(4) 'f32))
         (a (device-put a-host (host-device)))
         (b (device-put b-host (host-device)))
         (out (gather `((a . ,a) (b . ,b)) '(2 0 0)))
         (row (lambda (k) (map exact->inexact (iota 6 (* 6 k))))))
    (test "the rows of a, in the order asked, with repeats"
          (append (row 2) (row 0) (row 0))
          (morph->list-flat (device-get (cdr (assq 'a out)))))
    (test "the shape of a's selection" '(3 3 2) (vector->list (morph-shape (device-get (cdr (assq 'a out))))))
    (test "the rows of b, of dtype f32" '(1.0 0.0 0.0) (morph->list-flat (device-get (cdr (assq 'b out)))))
    (test-assert "the given arrays stay live" (and (device-array-live? a) (device-array-live? b)))
    (test-assert "a position outside the rows is an error naming it"
      (error-message-contains? (lambda () (gather `((a . ,a) (b . ,b)) '(0 4))) "row position 4"))
    (test-assert "arrays of different row counts are an error"
      (let ((short (device-put (make-morphism (f32vector 1.0 2.0) '(2) 'f32) (host-device))))
        (error-message-contains? (lambda () (gather `((a . ,a) (b . ,short)) '(0)))
                                 "b has 2 rows")))
    (test-assert "a missing array is an error naming it"
      (error-message-contains? (lambda () (gather `((a . ,a)) '(0))) "no device array for b"))))

(test-exit)
