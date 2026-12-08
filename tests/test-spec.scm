;; Tests for layer specs, variable trees and bound layers (nanograd-spec)

(import scheme
        (chicken base)
        (chicken blob)
        (chicken condition)
        (chicken file)
        (chicken format)
        (chicken random)
        (srfi 1)
        (srfi 4)
        test
        yasos
        (only cbor write-cbor-file)
        nanograd-autograd
        nanograd-spec
        nanograd-layer
        nanograd-optimizer)

;;; ==================================================================
;;; Test Utilities
;;; ==================================================================

(define (assert-shape expected-shape tensor name)
  (test-assert name (equal? expected-shape (tensor-shape tensor))))

(define (data->list t)
  (case (tensor-dtype t)
    ((f32) (f32vector->list (tensor-data t)))
    ((f64) (f64vector->list (tensor-data t)))))

(define (same-data? a b)
  (equal? (data->list a) (data->list b)))

;; A tensor sharing the data of T, cut from the gradient graph.
(define (detach t)
  (make-base-tensor (tensor-data t) (tensor-shape t) (tensor-dtype t) #f))

(define (make-input rows cols #!key (dtype 'f32) (requires-grad? #t))
  (let* ((n (* rows cols))
         (data (case dtype
                 ((f32) (list->f32vector (map (lambda (i) (* 0.1 (- i 3))) (iota n))))
                 ((f64) (list->f64vector (map (lambda (i) (* 0.1 (- i 3))) (iota n)))))))
    (make-base-tensor data (list rows cols) dtype requires-grad?)))

(define (raises? thunk)
  (condition-case (begin (thunk) #f)
    ((exn) #t)))

(define (snapshot vars)
  (map data->list (tree-leaves (vars-params vars))))

;; A stateful spec for testing state threading.  Its state is a
;; one-element tensor counting the calls made in training mode; the
;; output is the input unchanged.
(define (make-counter-spec name)
  (object
   ((spec? self) #t)
   ((spec-name self) name)
   ((spec-type self) 'counter)
   ((layer-init self #!key (rng #f))
    (make-vars '() (list (cons 'count (make-filled-tensor '(1) 0.0 'f64
                                                          requires-grad?: #f)))))
   ((layer-apply self vars x #!key (training? #f))
    (let ((state (vars-state vars)))
      (if training?
          (let ((c (f64vector-ref (tensor-data (tree-ref state '(count))) 0)))
            (values x (list (cons 'count (make-filled-tensor '(1) (+ c 1.0) 'f64
                                                             requires-grad?: #f)))))
          (values x state))))
   ((layer-config self) `((type . counter) (name . ,name)))))

(define (count-of state path)
  (f64vector-ref (tensor-data (tree-ref state path)) 0))

;;; ==================================================================
;;; Variable Trees
;;; ==================================================================

(test-group "Variable Trees"
  (let* ((a (make-filled-tensor '(2) 1.0 'f32))
         (b (make-filled-tensor '(3) 2.0 'f32))
         (c (make-filled-tensor '(1) 3.0 'f32))
         (tree `((block (w1 . ,a) (empty) (inner (b1 . ,b))) (head . ,c))))

    (test "Leaves in definition order" (list a b c) (tree-leaves tree))
    (test "Paths in definition order"
          '((block w1) (block inner b1) (head))
          (map car (tree-paths tree)))
    (test-assert "tree-ref finds a nested leaf" (eq? b (tree-ref tree '(block inner b1))))
    (test "tree-ref of empty path is the tree" tree (tree-ref tree '()))
    (test-assert "tree-ref of a missing path is an error"
                 (raises? (lambda () (tree-ref tree '(block w9)))))
    (test "tree-ref/default of a missing path" 'none
          (tree-ref/default tree '(block w9) 'none))

    (let ((mapped (tree-map (lambda (t) (scale-op t 2.0)) tree)))
      (test "tree-map keeps names and structure"
            (map car (tree-paths tree))
            (map car (tree-paths mapped)))
      (test "tree-map keeps the empty child" '()
            (tree-ref mapped '(block empty)))
      (test "tree-map applies to leaves" '(4.0 4.0 4.0)
            (data->list (tree-ref mapped '(block inner b1)))))

    (let ((replaced (tree-replace-leaves tree (list c b a))))
      (test-assert "tree-replace-leaves follows leaf order"
                   (eq? c (tree-ref replaced '(block w1))))
      (test-assert "too few leaves is an error"
                   (raises? (lambda () (tree-replace-leaves tree (list a)))))
      (test-assert "too many leaves is an error"
                   (raises? (lambda () (tree-replace-leaves tree (list a b c a))))))

    (test "path->string" "block/inner/b1" (path->string '(block inner b1)))
    (test "string->path" '(block inner b1) (string->path "block/inner/b1"))))

(test-group "Variables"
  (let* ((w (make-filled-tensor '(2 2) 1.0 'f32))
         (vars (make-vars `((weight . ,w)) '())))
    (test-assert "make-vars gives vars" (vars? vars))
    (test-assert "params tree" (eq? w (tree-ref (vars-params vars) '(weight))))
    (test "empty state" '() (vars-state vars))
    (let ((frozen (vars-map detach vars)))
      (test-assert "vars-map detach: no gradient"
                   (not (tensor-requires-grad? (tree-ref (vars-params frozen) '(weight)))))
      (test-assert "vars-map detach: shares data"
                   (eq? (tensor-data w)
                        (tensor-data (tree-ref (vars-params frozen) '(weight))))))))

;;; ==================================================================
;;; Dense Spec
;;; ==================================================================

(test-group "Dense Spec Variables"
  (let* ((spec (make-dense-spec 4 3 name: 'fc))
         (vars (layer-init spec rng: (make-rng 1))))
    (test-assert "spec? of a spec" (spec? spec))
    (test-assert "a spec is not a layer" (not (layer? spec)))
    (test "spec-name" 'fc (spec-name spec))
    (test "param paths" '((weight) (bias)) (map car (tree-paths (vars-params vars))))
    (assert-shape '(3 4) (tree-ref (vars-params vars) '(weight)) "weight shape (out, in)")
    (assert-shape '(3) (tree-ref (vars-params vars) '(bias)) "bias shape (out)")
    (test "bias is zero" '(0.0 0.0 0.0) (data->list (tree-ref (vars-params vars) '(bias))))
    (test "no state" '() (vars-state vars)))

  (let* ((spec (make-dense-spec 4 3 use-bias: #f))
         (vars (layer-init spec)))
    (test "use-bias #f: weight only" '((weight)) (map car (tree-paths (vars-params vars))))
    (test "bound layer without bias has one parameter" 1
          (length (parameters (bind spec vars)))))

  (let* ((spec (make-dense-spec 3 2 init: 'zeros bias-init: -5.0 dtype: 'f64 name: 'head))
         (vars (layer-init spec rng: (make-rng 1)))
         (rebuilt (config->spec (layer-config spec))))
    (test "init 'zeros gives a zero weight" (make-list 6 0.0)
          (data->list (tree-ref (vars-params vars) '(weight))))
    (test "bias-init fills the bias" '(-5.0 -5.0)
          (data->list (tree-ref (vars-params vars) '(bias))))
    (test "zero weight and bias-init give the bias as output" '(-5.0 -5.0)
          (let-values (((y s) (layer-apply spec vars (make-input 1 3 dtype: 'f64))))
            (data->list y)))
    (test "bias-init survives the configuration round trip" '(-5.0 -5.0)
          (data->list (tree-ref (vars-params (layer-init rebuilt)) '(bias))))))

(test-group "Seeded Initialization"
  (let* ((spec (make-dense-spec 5 4))
         (v1 (layer-init spec rng: (make-rng 42)))
         (v2 (layer-init spec rng: (make-rng 42)))
         (v3 (layer-init spec rng: (make-rng 43))))
    (test "same seed gives the same weights" (snapshot v1) (snapshot v2))
    (test-assert "different seeds give different weights"
                 (not (equal? (snapshot v1) (snapshot v3)))))

  (let* ((spec (make-dense-spec 16 32 init: 'lecun-normal dtype: 'f64))
         (w (data->list (tree-ref (vars-params (layer-init spec rng: (make-rng 5)))
                                  '(weight))))
         (bound (/ 2.0 (sqrt 16))))
    (test-assert "lecun-normal is truncated at two deviations"
                 (every (lambda (x) (<= (abs x) bound)) w))
    (test-assert "lecun-normal has spread"
                 (> (apply max w) (* 0.25 bound))))

  (let* ((spec (make-dense-spec 8 8 init: 'uniform dtype: 'f64))
         (w (data->list (tree-ref (vars-params (layer-init spec rng: (make-rng 5)))
                                  '(weight))))
         (a (* 0.5 (sqrt (/ 2.0 8)))))
    (test-assert "uniform init lies in sqrt(2/in) * [-1/2, 1/2)"
                 (every (lambda (x) (<= (- a) x a)) w))))

(test-group "Bound Forward Equals Apply"
  (let* ((spec (make-dense-spec 4 3 activation: (make-gelu) name: 'fc))
         (vars (layer-init spec rng: (make-rng 3)))
         (layer (bind spec vars))
         (x2 (make-input 5 4))
         (x1 (make-tensor32 (f32vector 0.3 -0.2 0.1 0.5) '(4))))
    (let-values (((y state) (layer-apply spec vars x2)))
      (test-assert "2D: forward = layer-apply, bit for bit"
                   (same-data? y (forward layer x2)))
      (test-assert "stateless apply returns the given state (eq?)"
                   (eq? state (vars-state vars))))
    (let-values (((y state) (layer-apply spec vars x1)))
      (test-assert "1D: forward = layer-apply, bit for bit"
                   (same-data? y (forward layer x1))))
    (test-assert "bound layer is a layer" (layer? layer))
    (test-assert "bound layer is not a spec" (not (spec? layer)))
    (test-assert "bound dense layer answers dense-layer?" (dense-layer? layer))
    (test "layer-name is the spec name as a string" "fc" (layer-name layer))
    (test "input size from the spec" 4 (layer-input-size layer))
    (test-assert "layer-spec" (eq? spec (layer-spec layer)))
    (test "parameters are the params leaves"
          (tree-leaves (vars-params vars)) (parameters layer))))

(test-group "Apply Does Not Mutate"
  (let* ((spec (make-dense-spec 4 3 activation: (make-relu)))
         (vars (layer-init spec rng: (make-rng 9)))
         (before (snapshot vars))
         (x (make-input 2 4))
         (x-before (data->list x)))
    (layer-apply spec vars x)
    (layer-apply spec vars x training?: #t)
    (test "variables unchanged by apply" before (snapshot vars))
    (test "input unchanged by apply" x-before (data->list x))))

(test-group "Frozen Variables"
  (let* ((spec (make-dense-spec 4 3 activation: (make-tanh)))
         (vars (layer-init spec rng: (make-rng 11)))
         (frozen (vars-map detach vars))
         (x (make-input 3 4))
         (xf (detach x)))
    (let-values (((y _) (layer-apply spec vars x))
                 ((yf _) (layer-apply spec frozen xf)))
      (test-assert "frozen variables give identical outputs" (same-data? y yf))
      (test-assert "frozen output requires no gradient"
                   (not (tensor-requires-grad? yf)))
      (test-assert "frozen output has no backward function"
                   (not (tensor-backward-fn yf))))))

(test-group "make-dense-layer Is a Bound Spec"
  (let ((layer (make-dense-layer 3 2 name: "Out")))
    (test-assert "bound layer" (bound-layer? layer))
    (test "name kept" "Out" (layer-name layer))
    (test-assert "dense spec" (dense-spec? (layer-spec layer)))
    (test "two parameters" 2 (length (parameters layer))))
  (set-pseudo-random-seed! (string->blob "dense-seed-17"))
  (let ((a (make-dense-layer 3 2)))
    (set-pseudo-random-seed! (string->blob "dense-seed-17"))
    (let ((b (make-dense-layer 3 2)))
      (test "global seed still controls default initialization"
            (map data->list (parameters a))
            (map data->list (parameters b))))))

;;; ==================================================================
;;; Sequential Spec
;;; ==================================================================

(test-group "Sequential Spec"
  (test-assert "duplicate sibling names are rejected"
               (raises? (lambda ()
                          (make-sequential-spec (list (make-dense-spec 2 2 name: 'a)
                                                      (make-dense-spec 2 2 name: 'a))))))
  (let* ((spec (make-sequential-spec
                (list (make-dense-spec 4 8 activation: (make-relu) name: 'hidden)
                      (make-dense-spec 8 2 name: 'out))
                name: 'mlp))
         (vars (layer-init spec rng: (make-rng 21)))
         (layer (bind spec vars))
         (x (make-input 3 4)))
    (test "paths name the children"
          '((hidden weight) (hidden bias) (out weight) (out bias))
          (map car (tree-paths (vars-params vars))))
    (test "sequential sizes" '(4 2)
          (list (layer-input-size spec) (layer-output-size spec)))
    (let-values (((y state) (layer-apply spec vars x)))
      (assert-shape '(3 2) y "output shape")
      (test-assert "stateless sequential returns the given state"
                   (eq? state (vars-state vars)))
      (test-assert "forward = apply" (same-data? y (forward layer x))))

    (zero-grad-layer! layer)
    (backward! (sum-tensor (forward layer x)))
    (test-assert "gradient reaches every leaf"
                 (every (lambda (p)
                          (any (lambda (g) (not (zero? g)))
                               (f32vector->list (tensor-grad p))))
                        (parameters layer)))))

(test-group "State Collection"
  (let* ((spec (make-sequential-spec
                (list (make-dense-spec 2 2 name: 'fc)
                      (make-counter-spec 'counter))))
         (vars (layer-init spec))
         (x (make-input 1 2)))
    (test "state holds only stateful children" '((counter count))
          (map car (tree-paths (vars-state vars))))
    (test "state tensors are not parameters" 2
          (length (tree-leaves (vars-params vars))))
    (let-values (((y s1) (layer-apply spec vars x training?: #t)))
      (test "apply returns the new state" 1.0 (count-of s1 '(counter count)))
      (test "apply leaves the old state" 0.0
            (count-of (vars-state vars) '(counter count))))
    (let-values (((y s0) (layer-apply spec vars x)))
      (test-assert "evaluation mode keeps the state (eq?)"
                   (eq? s0 (vars-state vars))))
    (let ((layer (bind spec vars)))
      (forward layer x)
      (forward layer x)
      (test "bound layer keeps state across calls" 2.0
            (count-of (vars-state (layer-vars layer)) '(counter count)))
      (set-eval-mode! layer)
      (forward layer x)
      (test "eval mode does not advance state" 2.0
            (count-of (vars-state (layer-vars layer)) '(counter count))))))

;;; ==================================================================
;;; Configurations and Checkpoints
;;; ==================================================================

(test-group "Configuration"
  (let* ((spec (make-sequential-spec
                (list (make-dense-spec 4 8 activation: (make-silu) use-bias: #f
                                       init: 'lecun-normal name: 'hidden)
                      (make-dense-spec 8 2 dtype: 'f32 name: 'out))
                name: 'mlp))
         (rebuilt (config->spec (layer-config spec))))
    (test "config round trip" (layer-config spec) (layer-config rebuilt))
    (test "rebuilt spec initializes the same tree"
          (map car (tree-paths (vars-params (layer-init spec))))
          (map car (tree-paths (vars-params (layer-init rebuilt)))))))

(test-group "Checkpoints"
  (let* ((spec (make-sequential-spec
                (list (make-dense-spec 4 8 activation: (make-relu) name: 'hidden)
                      (make-dense-spec 8 2 use-bias: #f name: 'out))
                name: 'mlp))
         (vars (layer-init spec rng: (make-rng 8)))
         (file "test-spec-checkpoint.cbor")
         (x (make-input 3 4)))
    (save-checkpoint file spec vars extra: '((step . 12)))
    (let-values (((spec2 vars2 extra) (load-checkpoint file)))
      (test "config restored" (layer-config spec) (layer-config spec2))
      (test "variables restored" (snapshot vars) (snapshot vars2))
      (test "extra data restored" 12 (cdr (assq 'step extra)))
      (test-assert "loaded parameters are trainable"
                   (every tensor-requires-grad? (tree-leaves (vars-params vars2))))
      (let-values (((y _) (layer-apply spec vars x))
                   ((y2 _) (layer-apply spec2 vars2 x)))
        (test-assert "same outputs after loading" (same-data? y y2))))

    (let* ((ser (vars->serializable vars))
           (other (make-sequential-spec
                   (list (make-dense-spec 4 6 activation: (make-relu) name: 'hidden)
                         (make-dense-spec 6 2 use-bias: #f name: 'out))
                   name: 'mlp)))
      (test-assert "loading into a spec of other shape is an error"
                   (raises? (lambda () (serializable->vars ser other)))))

    (let* ((ser (vars->serializable vars))
           (template (layer-init spec rng: (make-rng 99)))
           (vars3 (serializable->vars ser template)))
      (test "a variables tree serves as the template" (snapshot vars) (snapshot vars3))
      (test-assert "loading into a template of other shape is an error"
                   (raises? (lambda ()
                              (serializable->vars
                               ser (layer-init (make-sequential-spec
                                                (list (make-dense-spec 4 6 name: 'hidden)
                                                      (make-dense-spec 6 2 use-bias: #f
                                                                       name: 'out))
                                                name: 'mlp)))))))
    (delete-file* file)))

;;; ==================================================================
;;; Resuming Training From Checkpoints
;;; ==================================================================

(define (draws rng n)
  (map (lambda (i) (if (even? i) (rng-uniform rng) (rng-normal rng))) (iota n)))

(define (train-steps! spec vars opt x steps)
  (do ((k 0 (+ k 1))) ((= k steps))
    (for-each zero-grad! (tree-leaves (vars-params vars)))
    (let-values (((y _) (layer-apply spec vars x)))
      (backward! (sum-tensor y)))
    (step! opt)))

(define (make-test-mlp)
  (make-sequential-spec
   (list (make-dense-spec 4 8 activation: (make-relu) name: 'hidden)
         (make-dense-spec 8 2 name: 'out))
   name: 'mlp))

(test-group "Random Generator State"
  (let ((rng (make-rng 31)))
    (draws rng 7)
    (let* ((state (rng-state rng))
           (expected (draws rng 6)))
      (test "a generator from the state draws the same numbers"
            expected (draws (rng-from-state state) 6))
      (test "the state is a copy: later draws do not change it"
            expected (draws (rng-from-state state) 6))
      (let ((file "test-spec-rng.cbor"))
        (save-checkpoint file (make-dense-spec 2 2) (layer-init (make-dense-spec 2 2))
                         extra: `((rng . ,state)))
        (let-values (((spec vars extra) (load-checkpoint file)))
          (test "the state survives a checkpoint"
                expected (draws (rng-from-state (cdr (assq 'rng extra))) 6)))
        (delete-file* file))))
  (test-assert "rng-state of the global generator is an error"
               (raises? (lambda () (rng-state #f))))
  (test-assert "rng-from-state of other data is an error"
               (raises? (lambda () (rng-from-state '(1 2 3)))))
  (let ((ints (lambda (seed) (let ((rng (make-rng seed)))
                               (map (lambda (i) (rng-integer rng 5)) (iota 200))))))
    (test-assert "rng-integer draws exact integers in [0, n)"
                 (every (lambda (k) (and (integer? k) (exact? k) (<= 0 k 4))) (ints 7)))
    (test-assert "rng-integer draws every value in [0, n)"
                 (every (lambda (k) (memv k (ints 7))) '(0 1 2 3 4)))
    (test "rng-integer is reproducible from the seed" (ints 7) (ints 7))))

(test-group "Copying Variables In Place"
  (let* ((spec (make-test-mlp))
         (vars1 (layer-init spec rng: (make-rng 1)))
         (vars2 (layer-init spec rng: (make-rng 2)))
         (leaves2 (tree-leaves (vars-params vars2))))
    (test-assert "load-vars! returns its first argument"
                 (eq? vars2 (load-vars! vars2 (vars->serializable vars1))))
    (test "load-vars! copies the values" (snapshot vars1) (snapshot vars2))
    (test-assert "load-vars! keeps the tensor objects"
                 (every eq? leaves2 (tree-leaves (vars-params vars2))))
    (test-assert "the copy shares no data with the source"
                 (not (any eq?
                           (map tensor-data (tree-leaves (vars-params vars1)))
                           (map tensor-data leaves2))))
    (let ((vars3 (layer-init spec rng: (make-rng 3))))
      (vars-copy! vars2 vars3)
      (test "vars-copy! copies the values" (snapshot vars3) (snapshot vars2)))
    (test-assert "tree-copy! with other shapes is an error"
                 (raises? (lambda ()
                            (tree-copy! (vars-params vars2)
                                        (vars-params
                                         (layer-init (make-sequential-spec
                                                      (list (make-dense-spec 4 6 name: 'hidden)
                                                            (make-dense-spec 6 2 name: 'out))
                                                      name: 'mlp)))))))
    (test-assert "tree-copy! with other paths is an error"
                 (raises? (lambda ()
                            (tree-copy! (vars-params vars2)
                                        (vars-params
                                         (layer-init (make-sequential-spec
                                                      (list (make-dense-spec 4 8 name: 'first)
                                                            (make-dense-spec 8 2 name: 'out))
                                                      name: 'mlp)))))))))

(test-group "Checkpoints With Optimizer State"
  (let* ((spec (make-test-mlp))
         (x (make-input 3 4))
         (make-opt (lambda (vars)
                     (make-adamw (tree-leaves (vars-params vars))
                                 learning-rate: 0.01 weight-decay: 0.1)))
         (vars (layer-init spec rng: (make-rng 41)))
         (opt (make-opt vars))
         (file "test-spec-train-checkpoint.cbor")
         (plain "test-spec-plain-checkpoint.cbor"))
    (train-steps! spec vars opt x 3)
    (save-checkpoint file spec vars optimizer: opt extra: '((step . 3)))
    (save-checkpoint plain spec vars)
    (train-steps! spec vars opt x 2)
    (let-values (((spec2 vars2 extra) (load-checkpoint file)))
      (let ((opt2 (make-opt vars2)))
        (test-assert "load-checkpoint-optimizer! returns the optimizer"
                     (eq? opt2 (load-checkpoint-optimizer! file opt2)))
        (test "Adam step count restored" 3 (cdr (assq 'step (optimizer-state opt2))))
        (train-steps! spec2 vars2 opt2 x 2)
        (test "resuming equals an uninterrupted run" (snapshot vars) (snapshot vars2))))

    (let ((ckpt (read-checkpoint file)))
      (test "checkpoint-ref reads an entry" '((step . 3)) (checkpoint-ref ckpt 'extra))
      (test "checkpoint-ref default" 'none (checkpoint-ref ckpt 'missing 'none))
      (let-values (((spec3 vars3 extra3) (load-checkpoint ckpt)))
        (test "load-checkpoint accepts a checkpoint already read"
              (layer-config spec) (layer-config spec3))))

    (test-assert "a checkpoint saved without optimizer has no optimizer state"
                 (raises? (lambda ()
                            (let-values (((s v e) (load-checkpoint plain)))
                              (load-checkpoint-optimizer! plain (make-opt v))))))
    (test-assert "reading with another format is an error"
                 (raises? (lambda () (read-checkpoint file format: 'other-format))))
    (test-assert "a later version is an error"
                 (raises? (lambda ()
                            (write-cbor-file plain '((format . nanograd-spec-checkpoint)
                                                     (version . 2)))
                            (read-checkpoint plain))))
    (delete-file* file)
    (delete-file* plain)))

;;; ==================================================================
;;; Inputs With a Leading Batch Axis
;;; ==================================================================

;; A (2, 3, 4) input whose two (3, 4) halves are the examples.
(define (make-batch-input)
  (make-base-tensor (list->f64vector (map (lambda (i) (* 0.05 (- (* i i) 11))) (iota 24)))
                    '(2 3 4) 'f64 #t))

(define (example-of x b)
  (let ((shape (tensor-shape x)))
    (reshape (slice-tensor x b 1) (cdr shape))))

(test-group "Rank-3 Inputs"
  (let* ((spec (make-dense-spec 4 5 init: 'lecun-normal dtype: 'f64 name: 'd))
         (vars (layer-init spec rng: (make-rng 4)))
         (x (make-batch-input)))
    (let-values (((y _) (layer-apply spec vars x)))
      (test "dense output keeps the leading axes" '(2 3 5) (tensor-shape y))
      (let-values (((y0 _) (layer-apply spec vars (detach (example-of x 0))))
                   ((y1 _) (layer-apply spec vars (detach (example-of x 1)))))
        (test "dense on a batch equals dense on each example"
              (append (data->list y0) (data->list y1))
              (data->list y)))
      ;; The weight gradient of the batch is the sum over the examples.
      (backward! (sum-tensor y))
      (let ((w (tree-ref (vars-params vars) '(weight))))
        (let ((g-total (f64vector->list (tensor-grad w))))
          (zero-grad! w)
          (let-values (((y0 _) (layer-apply spec vars (detach (example-of x 0)))))
            (backward! (sum-tensor y0)))
          (let-values (((y1 _) (layer-apply spec vars (detach (example-of x 1)))))
            (backward! (sum-tensor y1)))
          (test-assert "weight gradient is the sum over examples"
                       (every (lambda (a b) (< (abs (- a b)) 1e-12))
                              g-total (f64vector->list (tensor-grad w)))))
        (test-assert "input gradient has the input shape"
                     (= 24 (f64vector-length (tensor-grad x)))))))

  (let* ((x (make-batch-input))
         (w (make-base-tensor (f64vector 1.0 0.5 2.0 -1.0) '(4) 'f64 #f))
         (y (rmsnorm x w epsilon: 1e-5))
         (rows (rmsnorm (detach (reshape x '(6 4))) w epsilon: 1e-5)))
    (test "rmsnorm keeps the shape" '(2 3 4) (tensor-shape y))
    (test "rmsnorm normalizes each vector of the last axis"
          (data->list rows) (data->list y))
    (backward! (sum-tensor (mul y y)))
    (test-assert "rmsnorm passes a gradient to the input"
                 (f64vector? (tensor-grad x)))))

(test-group "Dense Serialization Without Bias"
  (let* ((layer (make-dense-layer 3 2 use-bias: #f name: "NoBias"))
         (file "test-spec-nobias.ngrd")
         (x (make-input 2 3)))
    (save-model layer file)
    (let ((loaded (load-model file)))
      (test "one parameter after loading" 1 (length (parameters loaded)))
      (test-assert "same output after loading"
                   (same-data? (forward layer x) (forward loaded x))))
    (delete-file* file)))

(test-exit)
