;;; nanograd/array-morphisms-nanograd.scm
;;;
;;; Integration: lazy (array-morphisms-backed) tensors for nanograd.
;;;
;;; Extends the YASOS tensor protocol with non-strict tensors that wrap
;;; morph-variable nodes from array-morphisms-grad.  The existing nanograd
;;; backward! topo-sort and all optimizers work unchanged because:
;;;
;;;   1. make-lazy-tensor implements the full YASOS tensor protocol.
;;;   2. tensor-data and tensor-grad return SRFI-4 vectors (realized
;;;      on demand), satisfying the optimizer's expectations.
;;;   3. tensor-children and tensor-backward-fn route through the AM
;;;      gradient graph, so backward! on a lazy tensor delegates to
;;;      array-morphisms-grad:backward! which handles morphism gradients.
;;;
;;; Key optimizer enhancement: am-realize-grads/ctx realizes ALL parameter
;;; gradient morphisms through a shared morphism-context, enabling the
;;; context's graph-coloring buffer allocator to find reuse opportunities
;;; ACROSS the entire backward graph.  After the first training step the
;;; context is finalized and subsequent steps replay into the buffer pool.

(module nanograd-array-morphisms

  (;; Core lazy tensor
   make-lazy-tensor
   lazy-tensor-morph-variable
   get-or-make-lazy

   ;; Operands of lazy operations
   lazy-operand-var

   ;; Activation bridge
   activation-forward-am

   ;; Loss functions
   am-mse-loss
   am-cross-entropy-loss
   am-stablemax-cross-entropy-loss
   am-binary-cross-entropy-with-logits
   am-argmax-correct

    ;; AM-backed layers (satisfy nanograd layer? protocol)
    make-am-dense-layer
    make-am-conv2d-layer
    make-am-batch-norm
    make-am-sequential
    make-am-flatten

   ;; Parameter / gradient helpers
   am-parameters
   am-zero-grad!

   ;; Memory reuse integration
   make-am-training-context
   am-forward/ctx
   am-backward!/ctx
   am-realize-grads/ctx
   am-training-step
   am-training-step/ssa
   am-forward/ssa
   am-replay-plan-stats
   am-finalize-context!

   ;; Compiled functions over tensors and variable trees
   vars->lazy
   make-am-function
   am-function?
   am-function-call
   am-function-place
   am-function-placed?
   am-function-placed-arrays
   am-function-placed-function
   am-function-with-update
   am-function-call/async
   am-function-scalar-output
   am-function-trace-with-arguments?
   am-function-specialized?
   am-binding-leaves
   am-function-specializations
   am-function-stats
   am-function-plan-summary
   am-function-prepare!
   am-function-memory
   am-function-forget!
   am-function->op

   ;; Host arrays as vectors
   morphism->srfi4
   am-reset-context!

   ;; Buffer utilities
   fresh-copy-morphism)

  (import scheme (chicken base))
  (import (only srfi-1 map filter fold for-each any every append-map filter-map iota make-list
                      last drop-right))
  (import srfi-4)
  (import (only srfi-69 make-hash-table hash-table-ref hash-table-ref/default hash-table-set! eq?-hash))
  (import yasos)
  (import datatype matchable)
  (import array-morphisms-core)
  (import array-morphisms-basic-ops)
  (import array-morphisms-structural-ops)
  (import array-morphisms-realization)
  (import array-morphisms-context)
  ;; Prefix all array-morphisms-grad exports with "am:" to avoid name
  ;; collisions with the YASOS operations of the same name from nanograd-autograd.
  (import (prefix array-morphisms-grad am:))
  (import array-morphisms-ssa)
  (import array-morphisms-function)
  (import (only (chicken format) sprintf))
  (import (only array-morphisms-device-array device? device-array? device-put device-get))
  (import (only (chicken memory) move-memory!))
  (import nanograd-autograd)
  (import (only nanograd-spec tree-map tree-paths tree-replace-leaves path->string
                            rng-normal))
  (import nanograd-layer)
  (import (only nanograd-optimizer step!))

  ;; YASOS operation to retrieve sub-layers from a sequential model.
  ;; Defined here (not in nanograd-layer) to keep changes local.
  (define-operation (inner-layers layer))


  ;;;; ================================================================
  ;;;; morph-variable <-> lazy-tensor identity caches
  ;;;;
  ;;;; Each morph-variable maps to at most one lazy-tensor and vice
  ;;;; versa.  get-or-make-lazy is the canonical constructor that
  ;;;; maintains this 1-to-1 correspondence.
  ;;;; ================================================================

  ;; Keyed by (am:var-name mv) — a gensym symbol — rather than the mv
  ;; record itself.  Symbol hashing in CHICKEN is content-based (the name
  ;; string), so the key is stable across minor GC moves.  Keying by the
  ;; record address would break: a minor GC that moves the record changes
  ;; its address and therefore its hash bucket, causing lookups to miss.
  (define *mv->lazy* (make-hash-table))

  (define (lazy-tensor-morph-variable lt)
    "Return the morph-variable underlying lazy tensor lt, or #f.
     Dispatches the lazy-tensor-mv method directly on the YASOS object
     rather than using an address-keyed hash table (which breaks after GC)."
    (and (lazy-tensor? lt) (lazy-tensor-mv lt)))

  (define (get-or-make-lazy mv)
    "Return the canonical lazy-tensor for morph-variable mv,
     creating it if necessary."
    (or (hash-table-ref/default *mv->lazy* (am:var-name mv) #f)
        (make-lazy-tensor mv)))


  ;;;; ================================================================
  ;;;; Type conversion helpers
  ;;;; ================================================================

  ;; Operations that only the SSA engine can execute.  Their morphism-expr
  ;; nodes carry an identity index function as a placeholder, so plain
  ;; realize cannot evaluate them.
  (define ssa-only-ops '(conv2d-fwd conv2d-bwd-data conv2d-bwd-weights))

  (define (contains-ssa-only-op? m)
    "True if the morphism DAG rooted at m has a node whose operation is in
     ssa-only-ops.  Shared nodes are visited once."
    (let ((visited (make-hash-table eq? eq?-hash)))
      (let walk ((m m))
        (let ((id (morph-stable-id m)))
          (and (not (hash-table-ref/default visited id #f))
               (begin
                 (hash-table-set! visited id #t)
                 (cases array-morphism m
                   (concrete-array (data shape strides offset dtype alloc-id batch-axis)
                     #f)
                   (morphism-expr (mid op operands idx-fn shape dtype metadata batch-axis)
                     (or (and (memq op ssa-only-ops) #t)
                         (any walk operands)))
                   (reduction-morphism (mid op operand reduce-axes idx-fn shape dtype batch-axis)
                     (walk operand)))))))))

  (define (realize-for-read m)
    "Realize morphism m to a concrete array.  Morphisms that contain
     SSA-only operations are compiled to an SSA program and executed with
     ssa-realize, which evaluates those operations by their reference
     decomposition; all others use realize."
    (if (contains-ssa-only-op? m)
        (car (ssa-realize (morphism-to-ssa (am:make-var m #f))))
        (realize m)))

  ;; Number of elements of the SRFI-4 vector v of the given dtype.
  (define (srfi4-length v dtype)
    (case dtype
      ((f32) (f32vector-length v))
      ((f64) (f64vector-length v))
      ((s32) (s32vector-length v))
      ((s64) (s64vector-length v))
      (else (error "srfi4-length: unsupported dtype" dtype))))

  (define (morphism->srfi4 m)
    "Realize morphism m and return a row-major SRFI-4 vector holding exactly
     its elements.  The array's own data vector is returned when it holds the
     elements in row-major order and nothing else; otherwise (a zero-copy
     transposed view, or a buffer from a morphism context that is larger than
     the array) the elements are copied into a fresh vector."
    (cases array-morphism (realize-for-read m)
      (concrete-array (data shape strides offset dtype alloc-id batch-axis)
        (let ((n     (shape-size shape))
              (nstrs (compute-strides shape)))
          (cond
           ((and (= offset 0) (equal? strides nstrs) (= n (srfi4-length data dtype)))
            data)
           ((equal? strides nstrs)
            ;; row-major inside a larger buffer: one block copy
            (let ((fresh (allocate-typed-vector dtype n))
                  (bytes (dtype-bytes dtype)))
              (move-memory! data fresh (* n bytes) (* offset bytes) 0)
              fresh))
           (else
              (let ((fresh (allocate-typed-vector dtype n)))
                (do ((i 0 (+ i 1)))
                    ((= i n) fresh)
                  (let* ((multi (linear-to-multi-index i shape))
                         (phys  (multi-to-linear-index multi strides offset)))
                    (typed-vector-set! fresh dtype i
                                       (typed-vector-ref data dtype phys)))))))))
      (else (error "morphism->srfi4: realization produced non-concrete result"))))

  (define (srfi4->morphism vec shape dtype)
    "Wrap a SRFI-4 vector as a zero-copy concrete-array morphism."
    (make-morphism vec (vector->list shape) dtype))

  (define (delta->morphism delta shape dtype)
    "Convert any gradient delta to a morphism.
     Accepts: array-morphism, lazy-tensor, strict tensor, or raw SRFI-4 vector."
    (cond
      ((array-morphism? delta) delta)
      ((lazy-tensor? delta)
       (am:var-value (lazy-tensor-morph-variable delta)))
      ((tensor? delta)
       (srfi4->morphism (tensor-data delta)
                        (list->vector (tensor-shape delta))
                        (tensor-dtype delta)))
      (else
       ;; raw SRFI-4 vector from existing nanograd backward-fns
       (srfi4->morphism delta shape dtype))))


  ;;;; ================================================================
  ;;;; make-lazy-tensor
  ;;;;
  ;;;; Creates a YASOS object implementing the full nanograd tensor
  ;;;; protocol.  The object wraps a morph-variable mv.
  ;;;;
  ;;;; Shape / dtype / requires-grad? are read from the morphism
  ;;;; without triggering realization.
  ;;;;
  ;;;; tensor-data: zero-copy for concrete-array parameters; triggers
  ;;;;   realize for abstract morphism-expr values.
  ;;;; tensor-grad: returns a freshly realized SRFI-4 vector each call
  ;;;;   (or #f if no gradient has been accumulated).
  ;;;;   Note: after am-realize-grads/ctx the gradient morphism is a
  ;;;;   concrete-array, so realize is instantaneous (data extraction).
  ;;;;
  ;;;; backward!: delegates to am:backward! mv (array-morphisms-grad)
  ;;;;   which knows how to handle lazy morphism gradients.  Does NOT
  ;;;;   use backward-impl! from nanograd-autograd (which expects SRFI-4
  ;;;;   gradient buffers for seeding).
  ;;;; ================================================================

  (define (make-lazy-tensor mv)
    "Create a YASOS lazy tensor wrapping morph-variable mv."
    (let ((lt
      (object
       ;; ---- Type predicates ----
       ((tensor?        self) #t)
       ((tensor32?      self) (eq? (morph-dtype (am:var-value mv)) 'f32))
       ((tensor64?      self) (eq? (morph-dtype (am:var-value mv)) 'f64))
       ((strict-tensor? self) #f)
       ((lazy-tensor?   self) #t)

       ;; ---- Stable morph-variable accessor ----
       ;; Returns mv directly from the closure — no hash table needed.
       ;; This is GC-safe because mv is a live closure variable, not a
       ;; hash table key that could become stale after a minor GC moves mv.
       ((lazy-tensor-mv self) mv)

       ;; ---- Shape / dtype (no realization) ----
       ((tensor-shape self)
        (vector->list (morph-shape (am:var-value mv))))
       ((tensor-dtype self)
        (morph-dtype (am:var-value mv)))
       ((tensor-requires-grad? self)
        (am:var-requires-grad? mv))

       ;; ---- Data access ----
       ;; concrete-array: extract SRFI-4 vector zero-copy.
       ;; morphism-expr: realize on demand (may allocate).
       ;; For a row-major array whose data vector holds exactly its
       ;; elements, such as a parameter, this is the data vector itself, so
       ;; in-place updates reach the tensor.
       ((tensor-data self)
        (morphism->srfi4 (am:var-value mv)))

       ;; ---- Force to strict tensor ----
       ((tensor-force self)
        (make-base-tensor (tensor-data self)
                          (tensor-shape self)
                          (tensor-dtype self)
                          #f))

       ;; ---- Morphism access ----
       ((tensor-morphism-value self) (am:var-value mv))

       ;; ---- Gradient (realized on demand) ----
       ((tensor-grad self)
        (let ((mg (am:var-grad mv)))
          (if mg (morphism->srfi4 mg) #f)))

       ;; ---- Gradient accumulation ----
       ;; Accepts SRFI-4 vector (from strict backward-fns), strict tensor,
       ;; lazy tensor, or morphism.
       ((add-to-grad! self delta)
        (let ((g-morph (delta->morphism delta
                                        (morph-shape (am:var-value mv))
                                        (morph-dtype (am:var-value mv)))))
          (am:accumulate-grad! mv g-morph)))

       ;; ---- Gradient zeroing ----
       ((zero-grad! self) (am:zero-grad! mv))

       ;; ---- set-grad! ----
       ((set-grad! self g)
        (am:zero-grad! mv)
        (am:accumulate-grad! mv
          (delta->morphism g
                           (morph-shape (am:var-value mv))
                           (morph-dtype (am:var-value mv)))))

       ;; ---- Children for backward topo-sort ----
       ;; Maps AM parents to lazy tensors, then filters by requires-grad?.
       ((tensor-children self)
        (filter tensor-requires-grad?
                (map get-or-make-lazy (am:var-parents mv))))

       ;; ---- Backward function ----
       ;; Called by backward-impl! if used in a mixed strict+lazy graph.
       ;; For pure lazy graphs, backward! on a lazy tensor calls am:backward!
       ;; directly and this method is not invoked.
       ((tensor-backward-fn self)
        (let ((gfn (am:var-grad-fn mv)))
          (if gfn
              (lambda ()
                (let ((g (am:var-grad mv)))
                  (when g (gfn g))))
              #f)))

       ;; ---- set-backward-fn! ----
       ;; No-op: the AM gradient graph owns the backward connections.
       ((set-backward-fn! self fn inputs) (if #f #f))

       ;; ---- backward! ----
       ;; Delegates to array-morphisms-grad:backward! which handles
       ;; morphism gradients (morph-ones-like seed, lazy accumulation).
       ((backward! self)
        (when (am:var-requires-grad? mv)
          (am:backward! mv)))

       ;; ---- Operations protocol (nanograd-autograd, nanograd-layer) ----
       ;; Each method receives the arguments of the public function.
       ((tensor-add self a b) (lazy-elementwise 'add am:var+ a b))
       ((tensor-sub self a b) (lazy-elementwise 'sub am:var- a b))
       ((tensor-mul self a b) (lazy-elementwise 'mul am:var* a b))
       ((tensor-matmul self a b) (lazy-matmul a b))
       ((tensor-scale self x scalar) (lazy-scale x scalar))
       ((tensor-relu self x) (lazy-unary 'relu am:var-relu x))
       ((tensor-tanh self x) (lazy-unary 'tanh-op am:var-tanh x))
       ((tensor-sigmoid self x) (lazy-unary 'sigmoid am:var-sigmoid x))
       ((tensor-gelu self x) (lazy-unary 'gelu var-gelu x))
       ((tensor-silu self x) (lazy-unary 'silu var-silu x))
       ((tensor-softmax self x . options) (apply lazy-softmax x options))
       ((tensor-log-softmax self x . options) (apply lazy-log-softmax x options))
       ((tensor-rmsnorm self x weight . options) (apply lazy-rmsnorm x weight options))
       ((tensor-slice self x start length) (lazy-slice x start length))
       ((tensor-layer-norm self x gamma beta . options)
        (apply lazy-layer-norm x gamma beta options))
       ((tensor-dense-forward self weight bias activation input)
        (lazy-dense-forward weight bias activation input))

       ;; ---- Structural operations (zero-copy) ----
       ((reshape self new-shape)
        (get-or-make-lazy (am:var-reshape mv new-shape)))
       ((transpose-tensor self axes)
        (get-or-make-lazy (am:var-transpose mv axes)))

       )))
      ;; Cache by stable gensym symbol so get-or-make-lazy can deduplicate.
      (hash-table-set! *mv->lazy* (am:var-name mv) lt)
      lt))


  ;;;; ================================================================
  ;;;; Activation bridge
  ;;;;
  ;;;; Applies a nanograd activation object to a lazy tensor using
  ;;;; array-morphisms-grad var-* operations (lazy, no realization).
  ;;;; ================================================================

  (define (activation-forward-am act lt)
    "Apply nanograd activation act to lazy tensor lt.
     Returns a lazy tensor built from AM var-* operations."
    (let* ((mv (lazy-tensor-morph-variable lt))
           (dt (morph-dtype (am:var-value mv)))
           (name (activation-name act)))
      (cond
        ((string=? name "Identity") lt)

        ((string=? name "ReLU")
         (get-or-make-lazy (am:var-relu mv)))

        ((string=? name "Sigmoid")
         (get-or-make-lazy (am:var-sigmoid mv)))

        ((string=? name "Tanh")
         (get-or-make-lazy (am:var-tanh mv)))

        ((string=? name "GeLU")
         ;; gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
         (let* ((pi-factor 0.7978845608028654) ; sqrt(2/pi)
                (pf    (am:make-var (morph-from-list (list pi-factor) '(1) dt) #f))
                (c     (am:make-var (morph-from-list '(0.044715) '(1) dt) #f))
                (three (am:make-var (morph-from-list '(3.0) '(1) dt) #f))
                (two   (am:make-var (morph-from-list '(2.0) '(1) dt) #f))
                (half  (am:make-var (morph-from-list '(0.5) '(1) dt) #f))
                (one   (am:make-var (morph-from-list '(1.0) '(1) dt) #f))
                (x3    (am:var-pow mv three))
                (inner (am:var+ mv (am:var* c x3)))
                (arg   (am:var* pf inner))
                (t     (let* ((e2  (am:var* two arg))
                              (e2x (am:var-exp e2))
                              (em1 (am:var- e2x one))
                              (ep1 (am:var+ e2x one)))
                         (am:var/ em1 ep1)))
                (cdf   (am:var* half (am:var+ one t))))
           ;; cdf already holds 0.5 * (1 + tanh(...))
           (get-or-make-lazy (am:var* mv cdf))))

        ((string=? name "SiLU")
         ;; silu(x) = x * sigmoid(x)
         (let* ((sig-lt (activation-forward-am (make-sigmoid) lt))
                (sig-mv (lazy-tensor-morph-variable sig-lt)))
           (get-or-make-lazy (am:var* mv sig-mv))))

        (else
         (error "activation-forward-am: unknown activation" name)))))


  ;;;; ================================================================
  ;;;; Operations protocol
  ;;;;
  ;;;; Lazy versions of the strict operations of nanograd-autograd and
  ;;;; nanograd-layer, the methods of make-lazy-tensor.  They take the
  ;;;; arguments of the public functions and build array-morphisms-grad
  ;;;; graphs; nothing is computed until the graph is realized.  A strict
  ;;;; tensor among the operands becomes a constant of the graph when it
  ;;;; does not require gradients (a fixed norm weight, a mask); one that
  ;;;; requires gradients is an error, since its gradient would be lost.
  ;;;; ================================================================

  (define (operand-var who x)
    "The morph-variable of the operand X of the operation WHO."
    (cond ((lazy-tensor? x) (lazy-tensor-mv x))
          ((strict-tensor? x)
           (when (tensor-requires-grad? x)
             (error who "a strict tensor that requires gradients cannot be an operand of a lazy operation"
                    (tensor-shape x)))
           (am:make-var (srfi4->morphism (tensor-data x) (list->vector (tensor-shape x))
                                         (tensor-dtype x))
                        #f))
          (else (error who "not a tensor" x))))

  (define (lazy-operand-var who x)
    "The morph-variable of X as an operand of the lazy operation WHO: a
     lazy tensor's own, or a constant holding the data of a strict tensor
     that does not require gradients (one that does is an error)."
    (operand-var who x))

  (define (var-shape v) (vector->list (morph-shape (am:var-value v))))
  (define (var-dtype v) (morph-dtype (am:var-value v)))

  (define (scalar-var x dtype)
    "A constant of one element, X, broadcast against any shape."
    (am:make-var (morph-from-list (list (exact->inexact x)) '(1) dtype) #f))

  (define (last-axis v) (- (length (var-shape v)) 1))

  (define (operation-axis who axis v)
    (let* ((n (length (var-shape v)))
           (a (if (< axis 0) (+ n axis) axis)))
      (unless (and (>= a 0) (< a n))
        (error who "axis out of range" axis (var-shape v)))
      a))

  (define (lazy-elementwise who op a b)
    "OP on A and B element by element.  As in the strict operations, B
     may have another shape with the same number of elements; the result
     has the shape of A."
    (let* ((va (operand-var who a))
           (vb (operand-var who b))
           (sa (var-shape va))
           (sb (var-shape vb)))
      (get-or-make-lazy
       (op va (cond ((equal? sa sb) vb)
                    ((= (apply * sa) (apply * sb)) (am:var-reshape vb sa))
                    (else (error who "operands differ in size" sa sb)))))))

  (define (lazy-unary who f x)
    (get-or-make-lazy (f (operand-var who x))))

  (define (lazy-scale x scalar)
    (let ((v (operand-var 'scale-op x)))
      (get-or-make-lazy (am:var* v (scalar-var scalar (var-dtype v))))))

  (define (lazy-matmul a b)
    "Matrix times matrix, or matrix times vector."
    (let* ((va (operand-var 'matmul-op a))
           (vb (operand-var 'matmul-op b))
           (sa (var-shape va))
           (sb (var-shape vb)))
      (get-or-make-lazy
       (cond ((and (= (length sa) 2) (= (length sb) 2)) (am:var-matmul va vb))
             ((and (= (length sa) 2) (= (length sb) 1))
              (am:var-reshape (am:var-matmul va (am:var-reshape vb (list (car sb) 1)))
                              (list (car sa))))
             (else (error 'matmul-op "expected a matrix times a matrix or a vector" sa sb))))))

  (define (var-gelu v)
    "GeLU with the tanh approximation, as the strict gelu:
     x / 2 (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))."
    (let* ((dt (var-dtype v))
           (inner (am:var+ v (am:var* (scalar-var 0.044715 dt) (am:var* v (am:var* v v)))))
           (t (am:var-tanh (am:var* (scalar-var 0.7978845608028654 dt) inner))))
      (am:var* (am:var* (scalar-var 0.5 dt) v) (am:var+ (scalar-var 1.0 dt) t))))

  (define (var-silu v)
    (am:var* v (am:var-sigmoid v)))

  (define (shifted-by-max v axis)
    "V minus its maximum along AXIS.  The maximum is a constant of the
     graph, which leaves the gradients of softmax and log-softmax
     unchanged, since both are invariant under such a shift."
    (am:var- v (am:make-var (morph-reduce 'max (am:var-value v) (list axis) #t) #f)))

  (define (lazy-softmax x #!key (axis -1))
    (let* ((v (operand-var 'softmax x))
           (ax (operation-axis 'softmax axis v))
           (e (am:var-exp (shifted-by-max v ax))))
      (get-or-make-lazy (am:var/ e (am:var-sum e (list ax) #t)))))

  (define (lazy-log-softmax x #!key (axis -1))
    (let* ((v (operand-var 'log-softmax x))
           (ax (operation-axis 'log-softmax axis v))
           (s (shifted-by-max v ax)))
      (get-or-make-lazy
       (am:var- s (am:var-log (am:var-sum (am:var-exp s) (list ax) #t))))))

  (define (lazy-slice x start length)
    "The LENGTH entries of X along its first axis from START: a gather
     with the indices START .. START + LENGTH - 1, whose gradient adds back
     into those entries."
    (let* ((v (operand-var 'slice-tensor x))
           (n (car (var-shape v))))
      (unless (and (>= start 0) (> length 0) (<= (+ start length) n))
        (error 'slice-tensor "slice out of bounds" start length n))
      (get-or-make-lazy
       (am:var-gather v (morph-from-list (iota length start) (list length) 's32) axis: 0))))

  (define (lazy-rmsnorm x weight #!key (epsilon 1e-5))
    (let* ((v (operand-var 'rmsnorm x))
           (g (operand-var 'rmsnorm weight))
           (ax (last-axis v))
           (ms (am:var-mean (am:var* v v) (list ax) #t))
           (rms (am:var-sqrt (am:var+ ms (scalar-var epsilon (var-dtype v))))))
      (get-or-make-lazy (am:var* (am:var/ v rms) g))))

  (define (lazy-layer-norm x gamma beta #!key (epsilon 1e-5))
    (let* ((v (operand-var 'layer-norm x))
           (g (operand-var 'layer-norm gamma))
           (b (operand-var 'layer-norm beta))
           (ax (last-axis v))
           (d (am:var- v (am:var-mean v (list ax) #t)))
           (var (am:var-mean (am:var* d d) (list ax) #t))
           (sd (am:var-sqrt (am:var+ var (scalar-var epsilon (var-dtype v))))))
      (get-or-make-lazy (am:var+ (am:var* (am:var/ d sd) g) b))))

  (define (lazy-dense-forward weight bias activation input)
    "The dense layer on every vector along the last axis of INPUT: the
     rows are one matrix product with the transposed weight, then the
     bias and the activation."
    (let* ((w (operand-var 'dense-forward weight))
           (x (operand-var 'dense-forward input))
           (b (and bias (operand-var 'dense-forward bias)))
           (out-dim (car (var-shape w)))
           (in-dim (cadr (var-shape w)))
           (shape (var-shape x)))
      (unless (and (pair? shape) (= (last shape) in-dim))
        (error 'dense-forward "input size mismatch" in-dim shape))
      (let* ((rows (if (= (length shape) 2)
                       x
                       (am:var-reshape x (list (quotient (apply * shape) in-dim) in-dim))))
             (y (am:var-matmul rows (am:var-transpose w '(1 0))))
             (y (if b (am:var+ y b) y))
             (out-shape (append (drop-right shape 1) (list out-dim))))
        (activation-forward activation
                            (get-or-make-lazy (if (= (length shape) 2)
                                                  y
                                                  (am:var-reshape y out-shape)))))))


  ;;;; ================================================================
  ;;;; Loss functions
  ;;;; ================================================================

  (define (am-mse-loss pred-lt target-lt)
    "Mean squared error loss.  Both arguments are lazy tensors.
     Returns a scalar lazy tensor."
    (let* ((p   (lazy-tensor-morph-variable pred-lt))
           (t   (lazy-tensor-morph-variable target-lt))
           (dt  (morph-dtype (am:var-value p)))
           (two (am:make-var (morph-from-list '(2.0) '(1) dt) #f)))
      (get-or-make-lazy
       (am:var-mean (am:var-pow (am:var- p t) two)))))

  ;; The targets, weights and masks of the losses below take no
  ;; gradient.  CONSTANT-VAR gives X as a variable without gradients: a
  ;; lazy tensor under stop-gradient, a strict tensor's data, or an
  ;; SRFI-4 vector of DTYPE elements, shaped SHAPE.
  (define (constant-var who x shape dtype)
    (cond ((lazy-tensor? x) (am:var-stop-gradient (lazy-tensor-mv x)))
          ((strict-tensor? x)
           (am:make-var (srfi4->morphism (tensor-data x) (list->vector (tensor-shape x))
                                         (tensor-dtype x))
                        #f))
          ((or (f32vector? x) (f64vector? x))
           (unless (= (srfi4-length x dtype) (apply * shape))
             (error who "vector length differs from the expected size" (apply * shape)))
           (am:make-var (srfi4->morphism x (list->vector shape) dtype) #f))
          (else (error who "expected a tensor or a numeric vector" x))))

  (define (as-shape v shape)
    (if (equal? (var-shape v) shape) v (am:var-reshape v shape)))

  ;; The smallest weight total that is not treated as zero.  Added to the
  ;; total of the weights of a weighted mean, it changes no positive total
  ;; representable next to the losses and makes a total of zero (all
  ;; weights zero, all weighted losses zero) give a loss of zero, as the
  ;; strict losses do.
  (define weight-total-floor 1e-30)

  (define (reduce-losses who per weights reduction)
    "Reduces the variable PER of losses with the optional variable WEIGHTS
     of the same shape: 'mean is the mean, or with weights the weighted sum
     over the total weight; 'sum the (weighted) sum; 'none the (weighted)
     losses themselves."
    (let ((weighted (if weights (am:var* per weights) per))
          (dt (var-dtype per)))
      (case reduction
        ((none) weighted)
        ((sum) (am:var-sum weighted))
        ((mean) (if weights
                    (am:var/ (am:var-sum weighted)
                             (am:var+ (am:var-sum weights) (scalar-var weight-total-floor dt)))
                    (am:var-mean weighted)))
        (else (error who "reduction must be mean, sum or none" reduction)))))

  (define (rows-cross-entropy who p lp targets weights reduction)
    "The cross-entropy of the rows of the logits variable P (rows, C)
     whose log-probabilities are the variable LP, with TARGETS, WEIGHTS
     and REDUCTION as for am-cross-entropy-loss, as a lazy tensor."
    (let* ((shape (var-shape p))
           (dt (var-dtype p))
           (rows (car shape))
           (target-shape (cond ((tensor? targets) (tensor-shape targets))
                               (else (list rows))))
           (per (cond ((equal? target-shape shape)
                       (am:var-negate
                        (am:var-sum (am:var* (constant-var who targets shape dt) lp) '(1))))
                      ((member target-shape (list (list rows) (list rows 1)))
                       (let ((ids (constant-var who targets target-shape dt)))
                         (am:var-negate
                          (am:var-reshape (am:var-gather-along lp (as-shape ids (list rows 1)) 1)
                                          (list rows)))))
                      (else (error who "targets must be one-hot (rows, C) or classes (rows)"
                                   target-shape shape))))
           (w (and weights (as-shape (constant-var who weights (list rows) dt) (list rows)))))
      (get-or-make-lazy (reduce-losses who per w reduction))))

  (define (logit-rows who logits)
    "The variable of the lazy tensor LOGITS, which must be (rows, C)."
    (let ((p (lazy-tensor-morph-variable logits)))
      (unless (= (length (var-shape p)) 2)
        (error who "logits must be (rows, classes)" (var-shape p)))
      p))

  (define (am-cross-entropy-loss logits targets #!key (weights #f) (reduction 'mean))
    "Softmax cross-entropy of the rows of LOGITS (rows, C), a lazy tensor
     of unnormalized scores, computed stably.

     TARGETS is either one-hot, of shape (rows, C), or the class of each
     row, of shape (rows) or (rows, 1), with integer values (s32, s64, or
     floats that are integers); a lazy tensor, a strict tensor or, for
     classes, an SRFI-4 vector.  A class index is read with a gather, so no
     one-hot matrix is built.  WEIGHTS, optional, multiplies the loss of
     each row: a tensor or an SRFI-4 vector of rows numbers.

     REDUCTION 'mean gives the mean over rows, or with WEIGHTS the weighted
     sum divided by the total weight (0 when every weight is 0); 'sum the
     (weighted) sum; 'none the (weighted) loss of each row, shape (rows).
     Targets and weights take no gradient.  The result is a lazy tensor."
    (let* ((p (logit-rows 'am-cross-entropy-loss logits))
           (lp (am:var- (shifted-by-max p 1)
                        (am:var-log (am:var-sum (am:var-exp (shifted-by-max p 1)) '(1) #t)))))
      (rows-cross-entropy 'am-cross-entropy-loss p lp targets weights reduction)))

  (define (am-stablemax-cross-entropy-loss logits targets #!key (weights #f) (reduction 'mean))
    "Stablemax cross-entropy of the rows of LOGITS (rows, C), a lazy
     tensor: the probability of class j is s(x_j) / sum_k s(x_k), with
     s(x) = x + 1 for x >= 0 and 1 / (1 - x) for x < 0 (see
     stablemax-cross-entropy-loss of nanograd-autograd).  TARGETS,
     WEIGHTS and REDUCTION as for am-cross-entropy-loss.

     s is built as r + 1 / (1 + r'), with r = (x + |x|) / 2 and
     r' = (|x| - x) / 2, so its gradient is exact at x = 0 as well.  The
     loss is computed in the dtype of the logits."
    (let* ((p (logit-rows 'am-stablemax-cross-entropy-loss logits))
           (dt (var-dtype p))
           (half (scalar-var 0.5 dt))
           (one (scalar-var 1.0 dt))
           (a (am:var-abs p))
           (s (am:var+ (am:var* half (am:var+ p a))
                       (am:var/ one (am:var+ one (am:var* half (am:var- a p))))))
           (lp (am:var- (am:var-log s) (am:var-log (am:var-sum s '(1) #t)))))
      (rows-cross-entropy 'am-stablemax-cross-entropy-loss p lp targets weights reduction)))

  (define (am-binary-cross-entropy-with-logits logits targets #!key (weights #f) (reduction 'mean))
    "Binary cross-entropy on the lazy tensor LOGITS, element by element:
     for a logit q and a target t in [0, 1],
       l = softplus(q) - t q,
     with softplus(q) = m + log(exp(-m) + exp(q - m)) and m = max(q, 0)
     held constant, which never overflows and whose gradient is exactly
     sigmoid(q) - t.  TARGETS has the shape of LOGITS (a tensor, or an
     SRFI-4 vector); WEIGHTS, optional, weights each element.  REDUCTION
     'mean, 'sum or 'none as for am-cross-entropy-loss, over all elements.
     Targets and weights take no gradient."
    (let* ((q (lazy-tensor-morph-variable logits))
           (shape (var-shape q))
           (dt (var-dtype q))
           (t (as-shape (constant-var 'am-binary-cross-entropy-with-logits targets shape dt) shape))
           (m (am:var-stop-gradient (am:var-relu q)))
           (softplus (am:var+ m (am:var-log (am:var+ (am:var-exp (am:var-negate m))
                                                    (am:var-exp (am:var- q m))))))
           (per (am:var- softplus (am:var* t q)))
           (w (and weights
                   (as-shape (constant-var 'am-binary-cross-entropy-with-logits weights shape dt)
                             shape))))
      (get-or-make-lazy (reduce-losses 'am-binary-cross-entropy-with-logits per w reduction))))

  (define (am-argmax-correct logits targets)
    "Per row of LOGITS (rows, C), a lazy tensor, 1 when the target class
     attains the row's maximum and 0 otherwise, as a lazy tensor (rows)
     of the logits' dtype without gradient.  TARGETS as for
     am-cross-entropy-loss: one-hot (rows, C) or classes (rows).  A row
     whose maximum is attained by several classes counts as correct when
     the target is one of them."
    (let* ((p (lazy-tensor-morph-variable logits))
           (shape (var-shape p))
           (dt (var-dtype p)))
      (unless (= (length shape) 2)
        (error 'am-argmax-correct "logits must be (rows, classes)" shape))
      (let* ((rows (car shape))
             (v (am:var-value p))
             (row-max (morph-reduce 'max v '(1) #t))
             (target-shape (if (tensor? targets) (tensor-shape targets) (list rows)))
             (target-logit
              (cond ((equal? target-shape shape)
                     ;; the largest logit among the target classes of the row
                     (let ((onehot (am:var-value (constant-var 'am-argmax-correct targets shape dt))))
                       (morph-reduce 'max (morph+ (morph* onehot v)
                                                  (morph* (morph- (morph-from-list '(1.0) '(1) dt) onehot)
                                                          (morph-from-list '(-1e30) '(1) dt)))
                                     '(1) #t)))
                    ((member target-shape (list (list rows) (list rows 1)))
                     (let ((ids (constant-var 'am-argmax-correct targets target-shape dt)))
                       (morph-gather-along v (am:var-value (as-shape ids (list rows 1))) 1)))
                    (else (error 'am-argmax-correct
                                 "targets must be one-hot (rows, C) or classes (rows)"
                                 target-shape shape)))))
        (get-or-make-lazy
         (am:var-reshape (am:make-var (morph-cast (morph>= target-logit row-max) dt) #f)
                         (list rows))))))


  ;;;; ================================================================
  ;;;; He initialization helper
  ;;;; ================================================================

  (define (he-init-vector n fan-in dtype rng)
    "Allocate and He-initialize a typed vector of length n.
     Values are ~ N(0, sqrt(2/fan_in)), drawn from RNG, a generator
     from make-rng, or from the global generator when RNG is #f."
    (let* ((std (sqrt (/ 2.0 (exact->inexact fan-in))))
           (v   (allocate-typed-vector dtype n)))
      (let loop ((i 0))
        (when (< i n)
          (typed-vector-set! v dtype i (* std (rng-normal rng)))
          (loop (+ i 1))))
      v))

  (define (zero-vector n dtype)
    "Allocate a zero-filled typed vector of length n."
    (let ((v (allocate-typed-vector dtype n)))
      (let loop ((i 0))
        (when (< i n)
          (typed-vector-set! v dtype i 0.0)
          (loop (+ i 1))))
      v))

  (define (ones-vector n dtype)
    "Allocate a ones-filled typed vector of length n."
    (let ((v (allocate-typed-vector dtype n)))
      (let loop ((i 0))
        (when (< i n)
          (typed-vector-set! v dtype i 1.0)
          (loop (+ i 1))))
      v))


  ;;;; ================================================================
  ;;;; make-am-dense-layer
  ;;;;
  ;;;; Dense (fully connected) layer with AM-backed parameters.
  ;;;;   W: [out-size, in-size]  He-initialized from the rng: generator
  ;;;;   b: [out-size]           zero-initialized
  ;;;;
  ;;;; Forward: activation(x @ W^T + b)
  ;;;;   x shape: [batch, in-size]
  ;;;;   result:  [batch, out-size]
  ;;;; ================================================================

  (define (make-am-dense-layer in-size out-size
                               #!key
                               (activation (make-identity))
                               (dtype 'f64)
                               (rng #f))
    (let* ((W-data (he-init-vector (* out-size in-size) in-size dtype rng))
           (b-data (zero-vector out-size dtype))
           (W-mv   (am:make-var
                    (make-morphism W-data (list out-size in-size) dtype)
                    #t))
           (b-mv   (am:make-var
                    (make-morphism b-data (list out-size) dtype)
                    #t))
           (W-lt   (get-or-make-lazy W-mv))
           (b-lt   (get-or-make-lazy b-mv)))
      (object
       ((layer? self) #t)
       ((dense-layer? self) #t)
       ((layer-name self) "am-dense")
       ((layer-input-size self) in-size)
       ((layer-output-size self) out-size)
       ((layer-activation self) activation)
       ((layer-norm self) #f)

       ((parameters self) (list W-lt b-lt))

       ((zero-grad-layer! self)
        (am:zero-grad! W-mv)
        (am:zero-grad! b-mv))

       ((set-training-mode! self training?) (if #f #f))
       ((set-eval-mode! self) (if #f #f))

       ;; forward: x-lt has shape [batch, in-size]
       ;; W has shape [out-size, in-size], so x @ W^T = [batch, in-size] @ [in-size, out-size]
       ;; We use var-matmul(x, W^T) = [batch, out-size]
       ((forward self x-lt)
        (let* ((x-mv  (lazy-tensor-morph-variable x-lt))
               (WT-mv (am:var-transpose W-mv '(1 0)))
               (xW    (am:var-matmul x-mv WT-mv))
               ;; broadcast bias: b has shape [out-size], xW has [batch, out-size]
               (pre   (am:var+ xW b-mv)))
          (activation-forward-am activation (get-or-make-lazy pre))))

       ((layer->serializable self) #f)
       ((save-layer self filepath) (if #f #f))
       )))


  ;;;; ================================================================
  ;;;; var-im2col helper
  ;;;;
  ;;;; Wraps im2col-morph as a proper morph-variable node with a
  ;;;; grad-fn that calls col2im-morph for the backward pass.
  ;;;; ================================================================

  (define (var-im2col x-mv kernel-size stride padding #!key (layout 'nchw))
    "Differentiable im2col: wraps structural im2col-morph with col2im backward."
    (let* ((x-morph  (am:var-value x-mv))
           (col      (im2col-morph x-morph kernel-size stride padding layout: layout))
           (col-mv   (am:make-var col #f)))
      (when (am:var-requires-grad? x-mv)
        ;; grad-fn: g_col -> g_x via col2im
        (am:morph-variable-grad-fn-set! col-mv
          (lambda (g-col)
            (let* ((x-shape (morph-shape x-morph))
                   (g-col-c (realize g-col))
                   (g-x     (col2im-morph g-col-c
                                          (vector->list x-shape)
                                          kernel-size
                                          stride
                                          padding)))
              (am:accumulate-grad! x-mv g-x))))
        (am:morph-variable-parents-set! col-mv (list x-mv)))
      col-mv))


  ;;;; ================================================================
  ;;;; Broadcast helper for 1-D channel parameters
  ;;;;
  ;;;; AM binary broadcasting aligns dimensions from the right, so a bias
  ;;;; or gamma/beta of shape [C] applied to a tensor of shape [N C ...]
  ;;;; does not line up with the channel axis.  Reshape the parameter to
  ;;;; [1 C 1 ...] so the trailing 1s match the trailing spatial dims and
  ;;;; the C aligns with the channel axis.
  ;;;; ================================================================

  (define (broadcast-channel-param mv target-rank)
    "Reshape a 1-D channel parameter morph-variable so it can be added or
     multiplied into tensors of rank target-rank where the channel axis is 1.
     [C] -> [1 C 1 ... 1] with (target-rank - 2) trailing ones."
    (let* ((shape (vector->list (morph-shape (am:var-value mv))))
           (rank (length shape)))
      (cond
       ((= rank 1)
        (let* ((C (car shape))
               (trailing-ones (make-list (max 0 (- target-rank 2)) 1))
               (new-shape (cons 1 (cons C trailing-ones))))
          (am:var-reshape mv new-shape)))
       ((= rank target-rank) mv)
       (else (error "broadcast-channel-param: unsupported parameter shape"
                    shape target-rank)))))

  ;;;; ================================================================
  ;;;; var-conv2d
  ;;;;
  ;;;; Differentiable conv2d as a single SSA op 'conv2d-fwd.
  ;;;; Avoids the intermediate col buffer that im2col + reshape + matmul
  ;;;; would allocate.
  ;;;;
  ;;;;   x-mv:  input               NCHW [N,C,H,W] or NHWC [N,H,W,C]
  ;;;;   wt-mv: transposed weights   [fan_in, out_ch]
  ;;;;   b-mv:  bias                 [out_ch]
  ;;;;   output morph-variable:      [N*OH*OW, out_ch]
  ;;;;
  ;;;; Backward is handled by compute-vjp! in ssa.scm which emits
  ;;;; 'conv2d-bwd-data, 'conv2d-bwd-weights, and '(reduce sum) ops.
  ;;;; ================================================================

  (define (var-conv2d x-mv wt-mv b-mv kernel-size stride padding layout)
    (let* ((x-morph  (am:var-value x-mv))
           (wt-morph (am:var-value wt-mv))
           (x-shape  (morph-shape x-morph))
           (wt-shape (morph-shape wt-morph))
           (nhwc?    (eq? layout 'nhwc))
           (rank     (vector-length x-shape))
           (N   (if (= rank 4) (vector-ref x-shape 0) 1))
           (C   (if nhwc?
                    (vector-ref x-shape 3)
                    (if (= rank 4) (vector-ref x-shape 1) (vector-ref x-shape 0))))
           (H   (if nhwc?
                    (vector-ref x-shape 1)
                    (if (= rank 4) (vector-ref x-shape 2) (vector-ref x-shape 1))))
           (W   (if nhwc?
                    (vector-ref x-shape 2)
                    (if (= rank 4) (vector-ref x-shape 3) (vector-ref x-shape 2))))
           (KH  (if (pair? kernel-size) (car kernel-size) kernel-size))
           (KW  (if (pair? kernel-size) (cadr kernel-size) kernel-size))
           (SH  (if (pair? stride)  (car stride)   stride))
           (SW  (if (pair? stride)  (cadr stride)  stride))
           (PH  (if (pair? padding) (car padding)  padding))
           (PW  (if (pair? padding) (cadr padding) padding))
           (OH      (compute-conv-output-size H KH SH PH))
           (OW      (compute-conv-output-size W KW SW PW))
           (out-ch  (vector-ref wt-shape 1))
           (out-shape (vector (* N OH OW) out-ch))
           (dtype   (morph-dtype x-morph))
           (out-morph
            (morphism-expr
             (gensym 'conv2d-)
             'conv2d-fwd
             (list x-morph wt-morph (am:var-value b-mv))
             (lambda (indices) indices)
             out-shape
             dtype
             `((kernel-size    . (,KH ,KW))
               (stride         . (,SH ,SW))
               (padding        . (,PH ,PW))
               (spatial-output . (,OH ,OW))
               ,@(if nhwc? '((layout . nhwc)) '()))
             0))
           (out-mv (am:make-var out-morph #f)))
      (am:morph-variable-parents-set! out-mv (list x-mv wt-mv b-mv))
      out-mv))


  ;;;; ================================================================
  ;;;; make-am-conv2d-layer
  ;;;;
  ;;;; 2-D convolution layer using var-conv2d (fused im2col + GEMM + bias).
  ;;;;   W: [out-ch, in-ch*KH*KW]  He-initialized from the rng: generator
  ;;;;   b: [out-ch]               zero-initialized
  ;;;;
  ;;;; Forward:
  ;;;;   y = conv2d-fwd(x, W^T, b)  ; fused, output [N*OH*OW, out_ch]
  ;;;; ================================================================

  (define (compute-conv-output-size input-size kernel-size stride padding)
    "Compute output spatial size for conv2d."
    (+ 1 (quotient (+ input-size (* 2 padding) (- kernel-size)) stride)))

  (define (make-am-conv2d-layer in-channels out-channels kernel-size
                                 #!key
                                 (stride 1)
                                 (padding 0)
                                 (activation (make-identity))
                                 (dtype 'f64)
                                 (rng #f))
    (let* ((KH (if (pair? kernel-size) (car kernel-size) kernel-size))
            (KW (if (pair? kernel-size)
                    (if (null? (cdr kernel-size)) (car kernel-size) (cadr kernel-size))
                    kernel-size))
            (fan-in  (* in-channels KH KW))
            (W-data  (he-init-vector (* out-channels fan-in) fan-in dtype rng))
            (b-data  (zero-vector out-channels dtype))
            (W-mv    (am:make-var
                      (make-morphism W-data (list out-channels fan-in) dtype)
                      #t))
            (b-mv    (am:make-var
                      (make-morphism b-data (list out-channels) dtype)
                      #t))
            (W-lt    (get-or-make-lazy W-mv))
            (b-lt    (get-or-make-lazy b-mv)))
       (object
        ((layer? self) #t)
        ((conv2d-layer? self) #t)
        ((layer-name self) "am-conv2d")
        ((layer-input-size self) in-channels)
        ((layer-output-size self) out-channels)
        ((layer-activation self) activation)
        ((layer-norm self) #f)

        ((parameters self) (list W-lt b-lt))

        ((zero-grad-layer! self)
         (am:zero-grad! W-mv)
         (am:zero-grad! b-mv))

        ((set-training-mode! self training?) (if #f #f))
        ((set-eval-mode! self) (if #f #f))

        ((forward self x-lt)
         (let* ((x-mv    (lazy-tensor-morph-variable x-lt))
                (x-morph (am:var-value x-mv))
                (x-shape (morph-shape x-morph))
                (rank    (vector-length x-shape))
                ;; Detect NHWC input: rank-4 with channels at index 3 matching in-channels
                (nhwc-in? (and (= rank 4)
                               (= (vector-ref x-shape 3) in-channels)))
                (N       (if (= rank 4) (vector-ref x-shape 0) 1))
                ;; NHWC: [N,H,W,C];  NCHW: [N,C,H,W]
                (H       (if nhwc-in? (vector-ref x-shape 1)
                             (if (= rank 4) (vector-ref x-shape 2) (vector-ref x-shape 1))))
                (W       (if nhwc-in? (vector-ref x-shape 2)
                             (if (= rank 4) (vector-ref x-shape 3) (vector-ref x-shape 2))))
                (OH      (compute-conv-output-size H KH stride padding))
                (OW      (compute-conv-output-size W KW stride padding))
                ;; WT: [fan_in, out_ch] — transposed view of W [out_ch, fan_in]
                (WT-mv   (am:var-transpose W-mv '(1 0)))
                ;; Fused im2col + GEMM + bias in single SSA op; output [N*OH*OW, out_ch]
                (pre-flat (var-conv2d x-mv WT-mv b-mv (list KH KW) stride padding
                                      (if nhwc-in? 'nhwc 'nchw)))
                (act-flat (activation-forward-am activation (get-or-make-lazy pre-flat)))
                (act-mv   (lazy-tensor-morph-variable act-flat))
                ;; act-flat [N*OH_OW, out_ch] is contiguous; reshape to NHWC [N,OH,OW,out_ch]
                ;; is a zero-copy ri-view (no transpose needed).
                (act-nhwc (am:var-reshape act-mv (list N OH OW out-channels))))
           (get-or-make-lazy act-nhwc)))

        ((layer->serializable self) #f)
        ((save-layer self filepath) (if #f #f))
        )))


  ;;;; ================================================================
  ;;;; make-am-batch-norm
  ;;;;
  ;;;; Batch normalization with learnable gamma and beta.
  ;;;;   gamma: [C]  ones-initialized
  ;;;;   beta:  [C]  zero-initialized
  ;;;;   running_mean, running_var: concrete-arrays (no gradient)
  ;;;; ================================================================

  (define (make-am-batch-norm num-features
                              #!key
                              (epsilon 1e-5)
                              (momentum 0.1)
                              (dtype 'f64))
    (let* ((gamma-data (ones-vector num-features dtype))
           (beta-data  (zero-vector num-features dtype))
           (rm-data    (zero-vector num-features dtype))
           (rv-data    (ones-vector num-features dtype))
           (gamma-mv   (am:make-var
                        (make-morphism gamma-data (list num-features) dtype)
                        #t))
           (beta-mv    (am:make-var
                        (make-morphism beta-data (list num-features) dtype)
                        #t))
           ;; Running stats: non-grad morph-variables (concrete-array wrappers)
           (rm-mv      (am:make-var
                        (make-morphism rm-data (list num-features) dtype)
                        #f))
           (rv-mv      (am:make-var
                        (make-morphism rv-data (list num-features) dtype)
                        #f))
           (gamma-lt   (get-or-make-lazy gamma-mv))
           (beta-lt    (get-or-make-lazy beta-mv))
           (training?  #t))
      (object
       ((layer? self) #t)
       ((batch-norm-2d? self) #t)
       ((layer-name self) "am-batch-norm")
       ((layer-input-size self) num-features)
       ((layer-output-size self) num-features)
       ((layer-activation self) (make-identity))
       ((layer-norm self) #f)

       ((parameters self) (list gamma-lt beta-lt))

       ((zero-grad-layer! self)
        (am:zero-grad! gamma-mv)
        (am:zero-grad! beta-mv))

       ((set-training-mode! self mode) (set! training? mode))
       ((set-eval-mode! self) (set! training? #f))

       ((forward self x-lt)
        (let* ((x-mv  (lazy-tensor-morph-variable x-lt))
               (x-v   (am:var-value x-mv))
               (dt    (morph-dtype x-v))
               (eps-v (am:make-var (morph-from-list (list epsilon) '(1) dt) #f)))
           (if training?
               ;; Training: normalize over batch dimension
               (let* ((mu    (am:var-mean x-mv '(0) #t))
                      (diff  (am:var- x-mv mu))
                      (var   (am:var-mean (am:var-pow diff
                                                      (am:make-var (morph-from-list '(2.0) '(1) dt) #f))
                                          '(0) #t))
                      (std   (am:var-sqrt (am:var+ var eps-v)))
                      (xhat  (am:var/ diff std))
                      (x-rank (vector-length (morph-shape x-v)))
                      (gamma-bcast (broadcast-channel-param gamma-mv x-rank))
                      (beta-bcast  (broadcast-channel-param beta-mv x-rank))
                      (out   (am:var+ (am:var* gamma-bcast xhat) beta-bcast)))
                 ;; Update running stats (in-place mutation of the concrete vector)
                 (let* ((mu-c    (realize (am:var-value mu)))
                        (var-c   (realize (am:var-value var)))
                        (mu-data  (cases array-morphism mu-c
                                    (concrete-array (data shape strides offset dtype2 alloc-id batch-axis) data)
                                    (else (morphism->srfi4 mu-c))))
                        (var-data (cases array-morphism var-c
                                    (concrete-array (data shape strides offset dtype2 alloc-id batch-axis) data)
                                    (else (morphism->srfi4 var-c))))
                        (n       num-features))
                   (let loop ((i 0))
                     (when (< i n)
                       (typed-vector-set! rm-data dtype i
                         (+ (* (- 1.0 momentum) (typed-vector-ref rm-data dtype i))
                            (* momentum (typed-vector-ref mu-data dtype i))))
                       (typed-vector-set! rv-data dtype i
                         (+ (* (- 1.0 momentum) (typed-vector-ref rv-data dtype i))
                            (* momentum (typed-vector-ref var-data dtype i))))
                       (loop (+ i 1)))))
                 (get-or-make-lazy out))
               ;; Eval: use running statistics
               (let* ((rm-lt  (get-or-make-lazy rm-mv))
                      (rv-lt  (get-or-make-lazy rv-mv))
                      (std    (am:var-sqrt (am:var+ rv-mv eps-v)))
                      (xhat   (am:var/ (am:var- x-mv rm-mv) std))
                      (x-rank (vector-length (morph-shape x-v)))
                      (gamma-bcast (broadcast-channel-param gamma-mv x-rank))
                      (beta-bcast  (broadcast-channel-param beta-mv x-rank))
                      (out    (am:var+ (am:var* gamma-bcast xhat) beta-bcast)))
                 (get-or-make-lazy out)))))

       ((layer->serializable self) #f)
       ((save-layer self filepath) (if #f #f))
       )))


  ;;;; ================================================================
  ;;;; make-am-flatten
  ;;;;
  ;;;; Flatten trailing dimensions for conv-to-dense transitions.
  ;;;;   4D: (N, C, H, W) -> (N, C*H*W)
  ;;;;   3D: (C, H, W)    -> (C*H*W)
  ;;;;   2D/1D: identity
  ;;;; ================================================================

  (define (make-am-flatten #!key (name "Flatten"))
    "Flatten layer for AM-backed models."
    (object
     ((layer? self) #t)
     ((flatten-layer? self) #t)
     ((layer-name self) name)
     ((layer-input-size self) #f)
     ((layer-output-size self) #f)
     ((layer-activation self) (make-identity))
     ((layer-norm self) #f)

     ((parameters self) '())
     ((zero-grad-layer! self) (void))
     ((set-training-mode! self training?) (void))
     ((set-eval-mode! self) (void))

     ((forward self x-lt)
      (let* ((mv (lazy-tensor-morph-variable x-lt))
             (shape (vector->list (morph-shape (am:var-value mv))))
             (rank (length shape)))
        (cond
         ((= rank 4)
          (let ((N (car shape))
                (flat (apply * (cdr shape))))
            (get-or-make-lazy (am:var-reshape mv (list N flat)))))
         ((= rank 3)
          (let ((flat (apply * shape)))
            (get-or-make-lazy (am:var-reshape mv (list flat)))))
         ((or (= rank 2) (= rank 1)) x-lt)
         (else (error 'make-am-flatten "cannot flatten tensor of rank" rank)))))

     ((layer->serializable self) #f)
     ((save-layer self filepath) (if #f #f))))

  ;;;; ================================================================
  ;;;; make-am-sequential
  ;;;; ================================================================

  (define (make-am-sequential layers)
    "Chain a list of AM-backed layers.  forward threads input through each."
    (object
     ((layer? self) #t)
     ((sequential? self) #t)
     ((inner-layers self) layers)
     ((layer-name self) "am-sequential")
     ((layer-input-size self)
      (layer-input-size (car layers)))
     ((layer-output-size self)
      (layer-output-size (car (reverse layers))))
     ((layer-activation self) (make-identity))
     ((layer-norm self) #f)

     ((parameters self)
      (append-map parameters layers))

     ((zero-grad-layer! self)
      (for-each zero-grad-layer! layers))

     ((set-training-mode! self mode)
      (for-each (lambda (l) (set-training-mode! l mode)) layers))
     ((set-eval-mode! self)
      (for-each set-eval-mode! layers))

     ((forward self x-lt)
      (fold (lambda (layer acc) (forward layer acc))
            x-lt
            layers))

     ((layer->serializable self) #f)
     ((save-layer self filepath) (if #f #f))
     ))


  ;;;; ================================================================
  ;;;; Parameter / gradient helpers
  ;;;; ================================================================

  (define (am-parameters layer)
    "Return the list of lazy tensor parameters for layer."
    (parameters layer))

  (define (am-zero-grad! layer)
    "Zero all parameter gradients for layer."
    (zero-grad-layer! layer))


  ;;;; ================================================================
  ;;;; Memory reuse integration
  ;;;;
  ;;;; Two contexts are used per training session:
  ;;;;   ctx-fwd  traces forward-pass realizations
  ;;;;   ctx-bwd  traces backward-pass gradient realizations
  ;;;;
  ;;;; KEY ENHANCEMENT: am-realize-grads/ctx realizes all leaf parameter
  ;;;; gradients through a SHARED context, so the context's graph-coloring
  ;;;; buffer allocator can find reuse opportunities across the entire
  ;;;; backward graph.  After the first training step the context is
  ;;;; finalized (buffer pool created) and subsequent steps replay into
  ;;;; pre-allocated buffers (~20% faster, ~70-80% fewer allocations).
  ;;;;
  ;;;; After am-realize-grads/ctx, each parameter's morph-variable-grad
  ;;;; is a concrete-array.  When the optimizer calls (tensor-grad param),
  ;;;; it calls morphism->srfi4 on the concrete-array which just extracts
  ;;;; the data pointer -- no re-computation.
  ;;;; ================================================================

  (define (make-am-training-context)
    "Return two fresh trace-mode contexts: forward and backward."
    (values (make-morphism-context) (make-morphism-context)))

  (define (am-forward/ctx ctx layer x-lt)
    "Run forward pass through ctx, returning a lazy tensor with concrete value.

     For sequential models, each sub-layer is processed individually so that
     each layer receives a concrete-valued input.  This keeps the lazy
     morphism-expr trees shallow (bounded by activation complexity, not by
     the number of layers), eliminating the O(N^2) lazy-subgraph embedding
     that occurs when the full sequential model is realized in one shot.

     For a single layer, the output is realized through ctx and packaged as
     a new morph-variable with concrete value, preserving the backward graph
     (parents + grad-fn) from the original forward computation."
    (if (sequential? layer)
        ;; Sequential: recurse per sub-layer so each gets a concrete input.
        (fold (lambda (sub-layer acc-lt)
                (am-forward/ctx ctx sub-layer acc-lt))
              x-lt
              (inner-layers layer))
        ;; Single layer: run forward, realize output, return concrete lazy tensor.
        (let* ((out-lt   (forward layer x-lt))
               (out-mv   (lazy-tensor-morph-variable out-lt))
               (val      (am:var-value out-mv))
               (realized (realize/ctx ctx val))
               (new-mv   (am:make-var realized (am:var-requires-grad? out-mv))))
          (am:morph-variable-grad-fn-set! new-mv (am:var-grad-fn out-mv))
          (am:morph-variable-parents-set! new-mv (am:var-parents out-mv))
          (get-or-make-lazy new-mv))))

  (define (am-backward!/ctx ctx loss-lt)
    "Run backward pass with eager intermediate gradient materialization.

     Unlike plain backward! (which builds the full lazy gradient graph and
     leaves realization to the caller), this function materializes each
     node's accumulated gradient through ctx BEFORE calling its grad-fn.
     This ensures every grad-fn receives a concrete upstream gradient, so
     the deltas it computes (and stores in parent grad fields) are shallow
     one-level morphisms rather than deep lazy chains.

     Combined with the layer-by-layer am-forward/ctx (which ensures forward
     activations are concrete), this gives O(N) backward instead of O(N^2):
       - each grad-fn receives a concrete g
       - each grad-fn reads concrete (var-value v) activations
       - each resulting delta is a 1-level morphism -> O(1) to realize

     For leaf parameters (no parents), the gradient is copied to a fresh
     non-pooled buffer so the optimizer can safely read it after the context
     pool is reused in the next training step."
    (let* ((root-mv (lazy-tensor-morph-variable loss-lt))
           (sorted  (am:topo-sort root-mv)))
      ;; Seed the root gradient (loss = 1.0)
      (am:accumulate-grad! root-mv
        (am:morph-ones-like (am:var-value root-mv)))
      ;; Process each node: materialize its accumulated grad, then propagate
      (for-each
       (lambda (mv)
         (let ((g   (am:var-grad mv))
               (gfn (am:var-grad-fn mv)))
           (when g
             (let* ((leaf?      (null? (am:var-parents mv)))
                    ;; Leaf parameters need a fresh copy: the pool buffer
                    ;; could be reused for intermediates in the next step.
                    (concrete-g (if leaf?
                                    (fresh-copy-morphism (realize/ctx ctx g))
                                    (realize/ctx ctx g))))
               (am:zero-grad! mv)
               (am:accumulate-grad! mv concrete-g)
               ;; Propagate concrete gradient to parents
               (when gfn (gfn concrete-g))))))
       sorted)))

  (define (fresh-copy-morphism m)
    "Copy a concrete-array to a fresh row-major non-pooled buffer (alloc-id = -1).
     Reads elements via multi-index access (respecting source strides) so that
     zero-copy transposed views are correctly de-transposed in the output."
    (cases array-morphism m
      (concrete-array (data shape strides offset dtype alloc-id batch-axis)
        (let* ((n     (shape-size shape))
               (fresh (allocate-typed-vector dtype n))
               (nstrs (compute-strides shape)))
          (do ((i 0 (+ i 1)))
              ((= i n))
            (let* ((multi (linear-to-multi-index i shape))
                   (phys  (multi-to-linear-index multi strides offset)))
              (typed-vector-set! fresh dtype i (typed-vector-ref data dtype phys))))
          (concrete-array fresh shape nstrs 0 dtype -1 batch-axis)))
      (else (error "fresh-copy-morphism: expected concrete-array" m))))

  (define (am-realize-grads/ctx ctx parameters)
    "Realize all parameter gradient morphisms through a shared context.

     This is the KEY optimizer enhancement.  After backward! all leaf
     parameter gradients are lazy morphism-expr trees.  Realizing them
     one by one (as the optimizer does via tensor-grad) misses buffer-
     reuse opportunities across the backward graph.

     By routing all gradient realizations through one shared context:
       - The context traces each allocation and its dependencies.
       - The graph-coloring allocator finds buffers that can be reused
         across different gradient computations (non-overlapping lifetimes).
       - After finalize-context! the buffer pool is created.
       - Subsequent training steps replay ALL gradient computations into
         the pool, achieving 70-80% allocation reduction.

     After this call, each parameter's morph-variable-grad is a
     concrete-array in a fresh (non-pooled) buffer.  The optimizer's
     (tensor-grad param) call then extracts the SRFI-4 data vector
     without re-computation, and without risk of aliasing."
    (for-each
     (lambda (param)
       (let* ((mv (lazy-tensor-morph-variable param))
              (g  (am:var-grad mv)))
         (when g
           ;; realize/ctx uses the pool for intermediate computations.
           ;; fresh-copy-morphism copies the FINAL result to a non-pooled
           ;; buffer so the pool can safely reuse the gradient slot for
           ;; the next parameter's intermediate computations.
           (let ((concrete-g (fresh-copy-morphism (realize/ctx ctx g))))
             (am:zero-grad! mv)
             (am:accumulate-grad! mv concrete-g)))))
     parameters))

  (define (am-finalize-context! ctx)
    "Finalize ctx: run lifetime analysis and create buffer pool."
    (finalize-context! ctx))

  (define (am-reset-context! ctx)
    "Reset ctx to replay mode for the next iteration."
    (reset-context! ctx))

  (define (am-training-step ctx-fwd ctx-bwd optimizer forward-fn loss-fn x-lt)
    "Integrated training step with two-context trace/replay.

     First call: both contexts trace buffer allocations.  After forward
     and backward realization, each context is finalized (buffer pool
     created from lifetime analysis).

     Subsequent calls: both contexts replay, reusing pre-allocated buffers.
     This yields ~20% faster wall time and ~70-80% fewer allocations per step.

     Workflow:
       1. am-forward/ctx ctx-fwd  -- forward, output realized via fwd pool
       2. loss-fn out-lt          -- loss (lazy morphism)
       3. backward! loss-lt       -- builds lazy gradient graph
       4. am-realize-grads/ctx    -- realizes ALL gradients via bwd pool
       5. [finalize if first step]
       6. step! optimizer         -- optimizer sees concrete SRFI-4 grads
       7. am-zero-grad! + reset   -- prepare for next step"
    (let* ((params   (am-parameters forward-fn))
           ;; Step 1: layer-by-layer forward pass (concrete intermediate outputs)
           (out-lt   (am-forward/ctx ctx-fwd forward-fn x-lt))
           ;; Step 2: loss (lazy morphism, no allocation)
           (loss-lt  (loss-fn out-lt)))
      ;; Step 3: backward with eager gradient materialization through ctx-bwd.
      ;; am-backward!/ctx processes nodes in topological order, realizing each
      ;; node's gradient through ctx-bwd before calling its grad-fn.  This
      ;; ensures each grad-fn receives a concrete upstream gradient and produces
      ;; shallow (1-level) deltas, giving O(N) total backward work.
      (am-backward!/ctx ctx-bwd loss-lt)
      ;; Step 4: after am-backward!/ctx, each parameter's grad is already a
      ;; concrete-array (fresh-copied from pool).  am-realize-grads/ctx is a
      ;; no-op for concrete grads but still needed for optimizer compatibility.
      (am-realize-grads/ctx ctx-bwd params)
      ;; Step 5: finalize contexts after the first step (check per-context mode
      ;; so that multiple context pairs can be used independently across calls).
      (unless (eq? (context-mode ctx-fwd) 'replay)
        (am-finalize-context! ctx-fwd))
      (unless (eq? (context-mode ctx-bwd) 'replay)
        (am-finalize-context! ctx-bwd))
      ;; Step 6: optimizer step (tensor-grad now returns concrete SRFI-4 vectors)
      (step! optimizer)
      ;; Step 7: zero gradients and reset contexts for next step
      (am-zero-grad! forward-fn)
      (am-reset-context! ctx-fwd)
      (am-reset-context! ctx-bwd)
      loss-lt))


  ;; ============================================================
  ;; SSA-based training step and forward pass
  ;;
  ;; Both are SSA functions (array-morphisms-function) that are
  ;; evaluated in the caller's context.  The first call for a context
  ;; builds the model's expression on the call's own arrays (the
  ;; input, the extra inputs and the parameters are arguments, traced
  ;; on their arrays so that the layers, which hold their parameters,
  ;; and the loss procedure, which holds its targets, reach the same
  ;; program constants) and compiles it; later calls bind this call's
  ;; arrays and replay the plan.
  ;; ============================================================

  ;; The compiled function of each context, keyed by morphism-context-id.
  (define *ssa-state-table*
    (make-hash-table))

  ;; Contexts whose compiled function has been checked after its first
  ;; call.
  (define *ssa-checked-table*
    (make-hash-table))

  (define (indexed-names prefix n)
    (map (lambda (i) (string->symbol (string-append prefix (number->string i)))) (iota n)))

  (define (lazy-value lt)
    (am:var-value (lazy-tensor-morph-variable lt)))

  (define (am-training-step/ssa ctx optimizer model loss-fn x-lt . extra-inputs)
    "Training step using pre-compiled SSA forward+backward program.

     First call for a given ctx compiles the joint program; subsequent calls
     replay it.  Each ctx has its own compiled program, so multiple models
     and batch sizes can coexist in the same session.
     Parameters updated in-place by the optimizer are automatically
     reflected in SSA constants across steps without re-registration.

     extra-inputs: additional lazy tensors whose values change every step
     (e.g. the target tensor for supervised learning).  Pass each one here
     AND capture it in loss-fn so its SSA constant is found at compile time
     and updated on every replay step."
    (let* ((ctx-id (morphism-context-id ctx))
           (params (am-parameters model))
           (p-names (indexed-names "param-" (length params)))
           (e-names (indexed-names "extra-" (length extra-inputs)))
           (f (or (hash-table-ref/default *ssa-state-table* ctx-id #f)
                  (let ((f (make-ssa-function
                            (lambda (args)
                              (let* ((x (get-or-make-lazy (cdr (assq 'input args))))
                                     (loss-lt (loss-fn (forward model x))))
                                `((loss . ,(lazy-tensor-morph-variable loss-lt)))))
                            wrt: p-names scalar-output: 'loss context: ctx trace-with-arguments?: #t
                            name: 'am-training-step/ssa)))
                    (hash-table-set! *ssa-state-table* ctx-id f)
                    f))))
      (let-values (((outputs grads)
                    (ssa-function-call
                     f (append `((input . ,(lazy-value x-lt)))
                               (map (lambda (n e) (cons n (lazy-value e))) e-names extra-inputs)
                               (map (lambda (n p) (cons n (lazy-value p))) p-names params)))))
        ;; Every parameter must appear in the traced program; checked
        ;; after the first call, which compiled it.
        (unless (hash-table-ref/default *ssa-checked-table* ctx-id #f)
          (let ((unused (cdr (assq 'unused (car (ssa-function-stats f))))))
            (when (any (lambda (n) (memq n unused)) p-names)
              (error 'am-training-step/ssa "some model parameters do not reach the loss"
                     (length params)
                     (- (length params) (length (filter (lambda (n) (memq n unused)) p-names))))))
          (hash-table-set! *ssa-checked-table* ctx-id #t))
        ;; Install gradients into morph-variables so optimizer can read them
        (for-each (lambda (p n)
                    (let ((mv (lazy-tensor-morph-variable p)))
                      (am:zero-grad! mv)
                      (am:accumulate-grad! mv (cdr (assq n grads)))))
                  params p-names)
        (step! optimizer)
        (am-zero-grad! model)
        ;; Return loss as a lazy tensor
        (get-or-make-lazy (am:make-var (cdr (assq 'loss outputs)) #f)))))

  ;; Forward-only functions compiled by am-forward/ssa, keyed like
  ;; *ssa-state-table*.
  (define *ssa-forward-table*
    (make-hash-table))

  (define (am-forward/ssa ctx model x-lt)
    "Forward pass of model on x-lt through a compiled SSA program, for
     inference.

     The first call for a given ctx compiles the forward program and runs it
     once to trace its buffer use; later calls replace the input with x-lt
     and replay the compiled plan.  The parameters are constants of the
     program that share their storage with the model, so every call sees
     the current weights.  A compiled program is fixed to the shape of its
     first input: use one ctx per input shape (for example per batch size).
     Do not use a ctx for both am-forward/ssa and am-training-step/ssa.

     Returns the output as a lazy tensor.  Its data lives in ctx's buffer
     pool and is overwritten by the next call with the same ctx, so read it
     (with tensor-data) before calling again."
    (let* ((ctx-id (morphism-context-id ctx))
           (x-morph (lazy-value x-lt))
           (f (or (hash-table-ref/default *ssa-forward-table* ctx-id #f)
                  (let ((f (make-ssa-function
                            (lambda (args)
                              (let ((out (forward model (get-or-make-lazy (cdr (assq 'input args))))))
                                `((output . ,(lazy-tensor-morph-variable out)))))
                            context: ctx trace-with-arguments?: #t name: 'am-forward/ssa)))
                    (hash-table-set! *ssa-forward-table* ctx-id f)
                    f))))
      (let ((specs (ssa-function-specializations f)))
        (when (and (pair? specs)
                   (not (equal? (cadr (assq 'input (car specs))) (vector->list (morph-shape x-morph)))))
          (error 'am-forward/ssa
                 "input shape differs from the one this context was compiled for"
                 (morph-shape x-morph) (cadr (assq 'input (car specs))))))
      (let-values (((outputs grads) (ssa-function-call f `((input . ,x-morph)))))
        (unless (hash-table-ref/default *ssa-checked-table* ctx-id #f)
          (when (memq 'input (cdr (assq 'unused (car (ssa-function-stats f)))))
            (error 'am-forward/ssa "the model output does not depend on the input"))
          (hash-table-set! *ssa-checked-table* ctx-id #t))
        (get-or-make-lazy (am:make-var (cdr (assq 'output outputs)) #f)))))


  ;;;; ================================================================
  ;;;; Compiled functions over tensors and variable trees
  ;;;;
  ;;;; make-am-function wraps an SSA function (array-morphisms-function)
  ;;;; for nanograd values.  Its arguments are strict tensors, lazy
  ;;;; tensors with concrete values, or variable trees of nanograd-spec;
  ;;;; a tree is passed to the compiled program as one argument per leaf,
  ;;;; named by the argument's name and the leaf's path.  The build
  ;;;; procedure sees lazy tensors, and lazy trees of the same names as the
  ;;;; trees bound.  Outputs come back as strict tensors, and gradients can
  ;;;; be written into the gradient vectors of the bound strict tensors,
  ;;;; so that clipping, optimizers and averaging run on them unchanged.
  ;;;; ================================================================

  (define (tensor->morphism t)
    "A concrete array over the values of tensor T: the data vector of a
     strict tensor, shared, or the concrete value of a lazy tensor."
    (cond ((lazy-tensor? t)
           (let ((m (am:var-value (lazy-tensor-morph-variable t))))
             (unless (concrete-array? m)
               (error 'am-function-call "a lazy argument must have a concrete value"))
             m))
          ((tensor? t)
           (make-morphism (tensor-data t) (tensor-shape t) (tensor-dtype t)))
          (else (error 'am-function-call "not a tensor" t))))

  (define (vars->lazy tree)
    "The variable tree TREE (a tree of nanograd-spec, such as a vars
     record or its params) with every tensor replaced by a lazy tensor
     over the same data vector, so that in-place changes of either are
     seen by both.  A lazy tensor requires grad when its tensor does."
    (tree-map (lambda (t)
                (get-or-make-lazy (am:make-var (tensor->morphism t) (tensor-requires-grad? t))))
              tree))

  ;; The compiled function, the predicate on argument names given as
  ;; wrt, and, during a call, the layout of its arguments, per argument
  ;; (root kind template leaf-names) with kind tensor or tree, and the
  ;; flat names to differentiate.
  (define-record-type am-function
    (%make-am-function build options core wrt-root? layout grad-names keys)
    am-function?
    (build am-function-build)
    (options am-function-options)        ; (max-specializations trace-with-arguments? name)
    (core am-function-core am-function-core-set!)
    (wrt-root? am-function-wrt-root?)
    (layout am-function-layout am-function-layout-set!)
    (grad-names am-function-grad-names am-function-grad-names-set!)
    (keys am-function-keys))             ; the keyword arguments it was made with, an alist

  (define (leaf-name root path)
    (string->symbol (string-append (symbol->string root) "/" (path->string path))))

  (define (as-morph-variable v)
    (cond ((lazy-tensor? v) (lazy-tensor-morph-variable v))
          ((am:morph-variable? v) v)
          (else (error 'make-am-function "an output must be a lazy tensor or a morph-variable" v))))

  (define (make-am-function build #!key (wrt '()) (scalar-output #f) (cotangents '())
                            (max-specializations #f) (context #f)
                            (trace-with-arguments? #f) (name 'am-function) (donate '())
                            (update #f) (update-arguments '()) (loss #f))
    "A compiled function over nanograd values (see make-ssa-function of
     array-morphisms-function).

     BUILD receives an association list from argument names to lazy
     tensors, or, for an argument bound to a variable tree, to a lazy
     tree of the same names; it returns an association list from output
     names to lazy tensors (or morph-variables).

     WRT lists the arguments to differentiate (or is a predicate on
     argument names).  A tensor argument in WRT is differentiated; for a
     tree argument in WRT, its leaves whose tensors require grad are.
     SCALAR-OUTPUT, COTANGENTS, MAX-SPECIALIZATIONS, CONTEXT and
     TRACE-WITH-ARGUMENTS? are as for make-ssa-function.  With
     TRACE-WITH-ARGUMENTS?, a lazy tensor bound as an argument is the same
     program constant as the lazy tensor itself, so BUILD may use the
     layers of a lazy model, which hold their parameters, with those
     parameters bound as arguments.

     DONATE lists pairs (output . argument), as for make-ssa-function:
     the output may be written into the memory of the device array bound
     to the argument, which the call consumes.  The argument is the name
     of a tensor binding.  Donation takes effect in calls on placed
     bindings (am-function-place and am-function-call/async); a call of
     am-function-call binds host arrays, which are not consumed, and
     returns a donated output as a new strict tensor.

     UPDATE and UPDATE-ARGUMENTS are as for make-ssa-function: UPDATE
     receives association lists from flat names (root, or root/path for a
     tree leaf) to morph-variables, of the arguments and of the gradients,
     and returns more outputs, computed in the same call, which then
     returns no gradients.  BUILD does not see the arguments named in
     UPDATE-ARGUMENTS, each of which must be bound to a tensor, a host
     array or a device array (see am-function-with-update)."
    (let* ((wrt-root? (cond ((procedure? wrt) wrt)
                            ((list? wrt) (lambda (r) (and (memq r wrt) #t)))
                            (else (error 'make-am-function "wrt must be a list or a predicate" wrt))))
           (_ (when loss
                (error 'make-am-function
                       (sprintf "there is no keyword loss:; name the scalar output whose gradients are wanted with scalar-output: '~a" loss))))
           (self (%make-am-function build (list max-specializations trace-with-arguments? name)
                                    #f wrt-root? '() '()
                                    `((wrt . ,wrt) (scalar-output . ,scalar-output)
                                      (cotangents . ,cotangents)
                                      (max-specializations . ,max-specializations)
                                      (context . ,context)
                                      (trace-with-arguments? . ,trace-with-arguments?)
                                      (name . ,name) (donate . ,donate))))
           (core (make-ssa-function
                  (lambda (flat-args)
                    (let* ((lazy-of (lambda (n) (get-or-make-lazy (cdr (assq n flat-args)))))
                           (args (map (lambda (entry)
                                        (let ((root (car entry))
                                              (kind (cadr entry))
                                              (template (caddr entry))
                                              (names (cadddr entry)))
                                          (cons root
                                                (if (eq? kind 'tensor)
                                                    (lazy-of root)
                                                    (tree-replace-leaves template (map lazy-of names))))))
                                      (filter (lambda (entry) (not (memq (car entry) update-arguments)))
                                              (am-function-layout self)))))
                      (map (lambda (o) (cons (car o) (as-morph-variable (cdr o))))
                           (build args))))
                  wrt: (lambda (n) (and (memq n (am-function-grad-names self)) #t))
                  scalar-output: scalar-output cotangents: cotangents
                  max-specializations: max-specializations context: context
                  trace-with-arguments?: trace-with-arguments? name: name
                  donate: donate update: update update-arguments: update-arguments)))
      (am-function-core-set! self core)
      self))

  (define (am-function-with-update f update #!key (update-arguments '()) (donate '()) (name #f))
    "A new compiled function that computes what the compiled function F
     computes and, in the same call, the outputs of UPDATE from its
     arguments and gradients (see make-am-function), such as an
     optimizer's step.

     F's build procedure and keyword arguments are kept; DONATE is added
     to F's donations, and NAME, when given, replaces its name.  F itself
     is not changed, and the two functions compile separately.  F must not
     run in a context of its own (context:)."
    (unless (am-function? f)
      (error 'am-function-with-update "the first argument is not a compiled function made by make-am-function"))
    (let* ((keys (am-function-keys f))
           (key (lambda (k) (cdr (assq k keys)))))
      (when (key 'context)
        (error 'am-function-with-update
               (sprintf "~a runs in a context of its own, which the new function cannot share" (key 'name))))
      (make-am-function (am-function-build f)
                        wrt: (key 'wrt) scalar-output: (key 'scalar-output)
                        cotangents: (key 'cotangents)
                        max-specializations: (key 'max-specializations)
                        trace-with-arguments?: (key 'trace-with-arguments?)
                        name: (or name (key 'name))
                        donate: (append (key 'donate) donate)
                        update: update update-arguments: update-arguments)))

  (define (morphism->tensor m copy?)
    ;; A strict tensor without gradient over the values of concrete array M.
    (let ((data (morphism->srfi4 m))
          (shape (vector->list (morph-shape m)))
          (dtype (morph-dtype m)))
      (make-base-tensor (if (and copy? (eq? data (concrete-data m)))
                            (copy-typed-vector data dtype)
                            data)
                        shape dtype #f)))

  (define (concrete-data m)
    (cases array-morphism m
      (concrete-array (data shape strides offset dtype alloc-id batch-axis) data)
      (else #f)))

  (define (copy-typed-vector v dtype)
    (let* ((n (srfi4-length v dtype))
           (out (allocate-typed-vector dtype n)))
      (move-memory! v out (* n (dtype-bytes dtype)))
      out))

  (define (dtype-bytes dtype)
    (case dtype ((f32 s32) 4) ((f64 s64) 8) (else (error "dtype-bytes: unsupported dtype" dtype))))

  (define (install-grad! t g)
    ;; Writes the gradient vector G into the gradient of the strict tensor T.
    (let* ((dtype (tensor-dtype t))
           (n (srfi4-length g dtype))
           (current (tensor-grad t)))
      (if (and current (= (srfi4-length current dtype) n))
          (move-memory! g current (* n (dtype-bytes dtype)))
          (set-grad! t (copy-typed-vector g dtype)))))

  (define (am-function-scalar-output f)
    "The name of the scalar output of the compiled function F, whose
     gradients a call computes, or #f."
    (ssa-function-scalar-output (am-function-core f)))

  (define (am-binding-leaves b)
    "The leaves of the binding B, a pair of an argument name and a tensor
     or a variable tree, as pairs (flat-name . tensor) in tree order: a
     tensor is one leaf named by the argument, a tree one leaf per tensor,
     named root/path (such as vars/params/l0/weight).  These are the names
     of the device arrays of am-function-place and of the gradients of
     am-function-call/async."
    (binding-leaves b))

  (define (binding-leaves b)
    ;; The leaves of binding B as (flat-name . tensor), in tree order.
    (let ((root (car b)) (v (cdr b)))
      (if (tensor? v)
          (list (cons root v))
          (map (lambda (p) (cons (leaf-name root (car p)) (cdr p))) (tree-paths v)))))

  (define (binding-layout b)
    ;; The layout entry (root kind template leaf-names) of binding B: a
    ;; tensor or device array is one leaf named by its root, a variable
    ;; tree one leaf per tensor, named root/path.
    (let ((root (car b)) (v (cdr b)))
      (if (or (tensor? v) (device-array? v))
          (list root 'tensor #f (list root))
          (list root 'tree v (map car (binding-leaves b))))))

  (define (binding-grad-names wrt-root? b)
    ;; The flat names of binding B to differentiate: all of a tensor or
    ;; device array whose root is in wrt, and the leaves of a tree in wrt
    ;; whose tensors require grad.
    (cond ((not (wrt-root? (car b))) '())
          ((or (tensor? (cdr b)) (device-array? (cdr b))) (list (car b)))
          (else (filter-map (lambda (l) (and (tensor-requires-grad? (cdr l)) (car l)))
                            (binding-leaves b)))))

  (define (call-with-layout f layout grad-names thunk)
    ;; Calls THUNK with the layout and the differentiated names of F set
    ;; for the build procedure, and clears them afterwards.
    (dynamic-wind
     (lambda ()
       (am-function-layout-set! f layout)
       (am-function-grad-names-set! f grad-names))
     thunk
     (lambda ()
       (am-function-layout-set! f '())
       (am-function-grad-names-set! f '()))))

  (define (run-am-function f bindings cotangents into)
    ;; Evaluates F; returns the outputs and the gradients as
    ;; association lists from flat names to arrays.
    (let* ((wrt-root? (am-function-wrt-root? f))
           (layout (map binding-layout bindings))
           (grad-names (append-map (lambda (b) (binding-grad-names wrt-root? b)) bindings))
           (flat (append-map (lambda (b)
                               (map (lambda (l) (cons (car l) (tensor->morphism (cdr l))))
                                    (binding-leaves b)))
                             bindings)))
      (call-with-layout
       f layout grad-names
       (lambda ()
         (ssa-function-call (am-function-core f) flat
                            cotangents: (map (lambda (c) (cons (car c) (tensor->morphism (cdr c))))
                                             cotangents)
                            into: (map (lambda (i) (cons (car i) (tensor-data (cdr i)))) into))))))

  (define (am-function-call f bindings #!key (cotangents '()) (copy? #f) (into '())
                            (install-grads? #f))
    "Evaluates the compiled function F on BINDINGS, an association list from
     argument names to strict tensors, lazy tensors with concrete values,
     or variable trees.  Returns two values: an association list from
     output names to strict tensors without gradients, and one from the
     differentiated arguments to their gradients (tensors, or for a tree
     a tree of the same names whose leaves are the gradient tensors, #f
     for leaves not differentiated).  COTANGENTS maps the function's
     cotangent outputs to tensors.

     Output and gradient tensors share the compiled function's buffers
     and are overwritten by its next call with the same argument shapes,
     unless COPY? is true.  INTO maps output names to strict tensors of
     the output's size: those outputs are written into their data
     vectors and returned as those tensors' values.  With INSTALL-GRADS?
     true, each gradient is also copied into the gradient vector of the
     strict tensor it belongs to."
    (let-values (((outs grads) (run-am-function f bindings cotangents into)))
      (let* ((wrt-root? (am-function-wrt-root? f))
             (grad-tensor (lambda (n)
                            (let ((g (assq n grads)))
                              (and g (morphism->tensor (cdr g) copy?)))))
             (grad-result
              (filter-map (lambda (b)
                            (and (wrt-root? (car b))
                                 (cons (car b)
                                       (if (tensor? (cdr b))
                                           (grad-tensor (car b))
                                           (tree-replace-leaves
                                            (cdr b) (map (lambda (l) (grad-tensor (car l)))
                                                         (binding-leaves b)))))))
                          bindings)))
        (when install-grads?
          (for-each (lambda (b)
                      (for-each (lambda (l)
                                  (let ((g (assq (car l) grads)))
                                    (when (and g (strict-tensor? (cdr l)))
                                      (install-grad! (cdr l) (morphism->srfi4 (cdr g))))))
                                (binding-leaves b)))
                    bindings))
        (values (map (lambda (o)
                       (cons (car o)
                             (if (device-array? (cdr o))
                                 (morphism->tensor (device-get (cdr o)) #f)
                                 (morphism->tensor (cdr o) (and copy? (not (assq (car o) into)))))))
                     outs)
                grad-result))))

  ;;;; Placed bindings.  am-function-place copies the bindings of a
  ;;;; function to a device once, as device arrays, and keeps the layout
  ;;;; and the differentiated names that the tensors give, so that later
  ;;;; calls on those device arrays see the same lazy trees and compute the
  ;;;; same gradients without reading the tensors again.

  (define-record-type am-function-placed
    (%make-am-function-placed function device layout grad-names arrays)
    am-function-placed?
    (function placed-function)
    (device placed-device)
    (layout placed-layout)
    (grad-names placed-grad-names)
    (arrays am-function-placed-arrays))   ; ((flat-name . device-array) ...)

  (define (am-function-place f bindings device #!key (arrays '()))
    "BINDINGS of the compiled function F placed on DEVICE (a device of
     array-morphisms-device-array), for am-function-call/async.

     BINDINGS is an association list from argument names to strict
     tensors, lazy tensors with concrete values, variable trees, or device
     arrays.  Each tensor, and each leaf of each tree, is copied to DEVICE
     as a device array; a device array is kept as it is.  ARRAYS is an
     association list from flat names (root, or root/path for a tree leaf,
     see am-binding-leaves) to device arrays already on DEVICE, such as the
     parameters of a training state: those leaves take these device arrays
     instead of copies.  The result also
     records how the arguments are laid out and which of their leaves F
     differentiates, as am-function-call would find them from the
     tensors: the leaves of a tree in F's wrt whose tensors require grad,
     and every tensor or device array in F's wrt.  Later changes to the
     tensors are not seen by the device arrays.

     am-function-placed-arrays gives the device arrays, as an association
     list from flat names (root, or root/path for a tree leaf) to device
     arrays."
    (unless (am-function? f)
      (error 'am-function-place "the first argument is not a compiled function made by make-am-function"))
    (unless (device? device)
      (error 'am-function-place "the device argument is not a device"))
    (for-each (lambda (b)
                (unless (and (pair? b) (symbol? (car b)))
                  (error 'am-function-place "each binding must be a pair of an argument name and a value"))
                (let ((v (cdr b)))
                  (unless (or (tensor? v) (device-array? v) (list? v))
                    (error 'am-function-place
                           (sprintf "the binding ~a is not a tensor, a variable tree or a device array"
                                    (car b))))))
              bindings)
    (let* ((wrt-root? (am-function-wrt-root? f))
           (layout (map binding-layout bindings))
           (grad-names (append-map (lambda (b) (binding-grad-names wrt-root? b)) bindings))
           (placed (append-map
                    (lambda (b)
                      (if (device-array? (cdr b))
                          (list b)
                          (map (lambda (l)
                                 (cons (car l)
                                       (cond ((assq (car l) arrays) => cdr)
                                             (else (device-put (tensor->morphism (cdr l)) device
                                                               label: (symbol->string (car l)))))))
                               (binding-leaves b))))
                    bindings)))
      (for-each (lambda (a)
                  (unless (assq (car a) placed)
                    (error 'am-function-place
                           (sprintf "arrays: ~a is not the flat name of a leaf of the bindings" (car a))))
                  (unless (device-array? (cdr a))
                    (error 'am-function-place (sprintf "arrays: the value for ~a is not a device array" (car a)))))
                arrays)
      (%make-am-function-placed f device layout grad-names placed)))

  (define (replacement-value root v)
    ;; The value bound for root ROOT given in replace:: a device array or a
    ;; host array as it is, a tensor as a host array over its values.
    (cond ((device-array? v) v)
          ((tensor? v) (tensor->morphism v))
          ((and (array-morphism? v) (concrete-array? v)) v)
          (else (error 'am-function-call/async
                       (sprintf "replace: the value for ~a is not a device array, a host array or a tensor"
                                root)))))

  (define (am-function-call/async f placed #!key (fetch '()) (replace '()))
    "Evaluates the compiled function F on PLACED, bindings placed on a
     device by am-function-place, without waiting for its work (see
     ssa-function-call/async).  Returns three values: an association list
     from output names to device arrays, or to array futures for the
     names in FETCH; one from the flat names of the differentiated leaves
     (root, or root/path for a tree leaf) to their gradients, as device
     arrays; and the completion of the call.

     REPLACE is an association list from names of tensor bindings, or flat
     names of tree leaves (root/path, see am-binding-leaves), to new values
     for this call only: device arrays, such as the donated outputs of the
     previous call or parameters updated on the device, or host arrays and
     tensors, which the call copies to the device.  A whole tree cannot be
     replaced; its leaves can.  The differentiated names stay those found
     when the bindings were placed.  An output donated to an argument consumes
     the device array bound to it, so the next call must replace that
     argument."
    (unless (am-function-placed? placed)
      (error 'am-function-call/async "the bindings were not placed by am-function-place"))
    (unless (eq? f (placed-function placed))
      (error 'am-function-call/async "the bindings were placed for another compiled function"))
    (let ((layout (placed-layout placed)))
      (for-each (lambda (r)
                  (unless (and (pair? r) (symbol? (car r)))
                    (error 'am-function-call/async
                           "replace: each entry must be a pair of an argument name and a value"))
                  (let ((entry (assq (car r) layout)))
                    (cond ((and entry (eq? (cadr entry) 'tree))
                           (error 'am-function-call/async
                                  (sprintf "replace: ~a is a variable tree; replace its leaves by their flat names, such as ~a"
                                           (car r) (car (cadddr entry)))))
                          ((not (assq (car r) (am-function-placed-arrays placed)))
                           (error 'am-function-call/async
                                  (sprintf "replace: ~a is not an argument or a tree leaf of the placed bindings" (car r)))))))
                replace)
      (call-with-layout
       f layout (placed-grad-names placed)
       (lambda ()
         (ssa-function-call/async (am-function-core f) (placed-flat placed replace) fetch: fetch)))))

  (define (am-function-placed-function placed)
    "The compiled function for which PLACED, bindings made by
     am-function-place, were placed."
    (placed-function placed))

  (define (placed-flat placed replace)
    ;; The flat bindings of PLACED with the values of REPLACE.
    (map (lambda (a)
           (let ((r (assq (car a) replace)))
             (if r (cons (car a) (replacement-value (car r) (cdr r))) a)))
         (am-function-placed-arrays placed)))

  (define (am-function-trace-with-arguments? f)
    "Whether the compiled function F is traced on its arguments
     (make-am-function's trace-with-arguments?)."
    (and (cadr (am-function-options f)) #t))

  (define (am-function-specialized? f placed #!key (replace '()))
    "Whether the compiled function F has a specialization for the shapes
     and dtypes of PLACED, bindings placed by am-function-place, with the
     values of REPLACE (as for am-function-call/async), so that a call on
     them would not trace.  The call that traces a function traced on its
     arguments must bind host arrays."
    (unless (and (am-function-placed? placed) (eq? f (placed-function placed)))
      (error 'am-function-specialized? "the bindings were not placed for this compiled function by am-function-place"))
    (call-with-layout
     f (placed-layout placed) (placed-grad-names placed)
     (lambda ()
       (and (ssa-function-specialization (am-function-core f) (placed-flat placed replace)) #t))))

  (define (am-function->op f)
    "A procedure over strict tensors that computes F and records the
     result in nanograd's autograd graph as a single node.

     The procedure takes bindings as am-function-call does (strict
     tensors and variable trees of strict tensors) and returns an
     association list from F's output names to new strict tensors.  When
     some bound tensor requires grad, the outputs require grad too, and
     backward! through any of them reaches one node whose backward step
     runs F's vector-Jacobian product with the gradients of all outputs
     (zeros for an output nothing used) and adds the results to the
     gradients of the bound tensors that require grad.

     The backward step computes the forward pass again rather than
     keeping its intermediate values, so it costs one more forward pass;
     the bound tensors must keep their values until backward! has run.
     Only F's build procedure, max-specializations, trace-with-arguments?
     and name are used: the node differentiates every bound tensor that
     requires grad, whatever F's wrt, scalar output and cotangents."
    (let* ((build (am-function-build f))
           (max-specs (car (am-function-options f)))
           (trace? (cadr (am-function-options f)))
           (name (caddr (am-function-options f)))
           (grad-roots '())
           (forward-fn (make-am-function build max-specializations: max-specs
                                         trace-with-arguments?: trace? name: name))
           (joint-fn (make-am-function build
                                       wrt: (lambda (r) (and (memq r grad-roots) #t))
                                       cotangents: 'all
                                       max-specializations: max-specs
                                       trace-with-arguments?: trace? name: name)))
      (lambda (bindings)
        (let* ((leaves (append-map (lambda (b) (map cdr (binding-leaves b))) bindings))
               (roots (filter-map (lambda (b)
                                    (and (any tensor-requires-grad? (map cdr (binding-leaves b)))
                                         (car b)))
                                  bindings)))
          (let-values (((outs grads) (am-function-call forward-fn bindings copy?: #t)))
            (if (null? roots)
                outs
                (let* ((dtype (tensor-dtype (cdar outs)))
                       (node (make-base-tensor (allocate-typed-vector dtype 1) '(1) dtype #t))
                       (results (map (lambda (o)
                                       (let ((t (cdr o)))
                                         (cons (car o)
                                               (make-base-tensor (tensor-data t) (tensor-shape t)
                                                                 (tensor-dtype t) #t))))
                                     outs)))
                  (for-each (lambda (r) (set-backward-fn! (cdr r) (lambda () #f) (list node)))
                            results)
                  (set-backward-fn!
                   node
                   (lambda ()
                     (set! grad-roots roots)
                     (let-values (((o g)
                                   (run-am-function
                                    joint-fn bindings
                                    (map (lambda (r)
                                           (let ((t (cdr r)))
                                             (cons (car r) (make-base-tensor (tensor-grad t) (tensor-shape t)
                                                                             (tensor-dtype t) #f))))
                                         results)
                                    '())))
                       (for-each (lambda (b)
                                   (for-each (lambda (l)
                                               (let ((gl (assq (car l) g)))
                                                 (when (and gl (tensor-requires-grad? (cdr l)))
                                                   (add-to-grad! (cdr l) (morphism->srfi4 (cdr gl))))))
                                             (binding-leaves b)))
                                 bindings)))
                   leaves)
                  results)))))))

  (define (am-function-specializations f)
    "The argument signatures of the specializations of F (see
     ssa-function-specializations); tree leaves appear under their flat
     names, root/path."
    (ssa-function-specializations (am-function-core f)))

  (define (am-function-stats f)
    "Statistics of the specializations of F (see ssa-function-stats)."
    (ssa-function-stats (am-function-core f)))

  (define (am-function-prepare! f bindings)
    "Compiles and traces the specialization of F for BINDINGS (as for
     am-function-call) without running the call; see
     ssa-function-prepare!.  Returns the specialization's statistics."
    (let* ((wrt-root? (am-function-wrt-root? f))
           (layout (map binding-layout bindings))
           (grad-names (append-map (lambda (b) (binding-grad-names wrt-root? b)) bindings))
           (flat (append-map (lambda (b)
                               (map (lambda (l) (cons (car l) (tensor->morphism (cdr l))))
                                    (binding-leaves b)))
                             bindings)))
      (call-with-layout f layout grad-names
                        (lambda () (ssa-function-prepare! (am-function-core f) flat)))))

  (define (am-function-memory f bindings)
    "The memory of the buffer pool of the specialization of F for
     BINDINGS (as for am-function-call), prepared by a dry trace if it is
     not yet; see ssa-function-memory.  Returns an association list with
     bytes, buffers and largest."
    (let* ((wrt-root? (am-function-wrt-root? f))
           (layout (map binding-layout bindings))
           (grad-names (append-map (lambda (b) (binding-grad-names wrt-root? b)) bindings))
           (flat (append-map (lambda (b)
                               (map (lambda (l) (cons (car l) (tensor->morphism (cdr l))))
                                    (binding-leaves b)))
                             bindings)))
      (call-with-layout f layout grad-names
                        (lambda () (ssa-function-memory (am-function-core f) flat)))))

  (define (am-function-plan-summary f)
    "A description of the replay plan and buffer pool of F's most recently
     used specialization (see ssa-function-plan-summary)."
    (ssa-function-plan-summary (am-function-core f)))

  (define (am-function-forget! f)
    "Drops all specializations of F."
    (ssa-function-forget! (am-function-core f)))

  (define (am-replay-plan-stats ctx)
    "Return alist of (tag . count) for the SSA replay plan compiled for ctx."
    (let ((f (hash-table-ref/default *ssa-state-table* (morphism-context-id ctx) #f)))
      (or (and f (pair? (ssa-function-specializations f))
               (cdr (assq 'plan (car (ssa-function-stats f)))))
          '())))

) ; end module array-morphisms-nanograd
