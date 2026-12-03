;; YASOS-based automatic differentiation framework

(module nanograd-autograd
  (
   ;; Tensor constructors
   make-tensor32 make-tensor64
   tensor? tensor32? tensor64?
   
   ;; Tensor accessors
   tensor-data tensor-grad tensor-shape
   tensor-children
   tensor-requires-grad? tensor-dtype
   tensor-backward-fn
   
   ;; Gradient operations
   zero-grad! backward!
   set-backward-fn! add-to-grad!
   set-grad!

   ;; Strict/lazy tensor predicates and operations
   strict-tensor? lazy-tensor?
   tensor-force tensor-morphism-value
   lazy-tensor-mv

   ;; Operations protocol: methods for tensor kinds other than strict
   tensor-add tensor-sub tensor-mul tensor-matmul tensor-scale
   tensor-relu tensor-tanh tensor-sigmoid tensor-gelu tensor-silu
   tensor-softmax tensor-log-softmax tensor-rmsnorm tensor-slice
   require-strict-tensors

   ;; Shared backward topo-sort (for lazy tensor integration)
   backward-impl!
   
   ;; Arithmetic operations
   add sub mul div safe-div
   
   ;; BLAS-based operations
   matmul-op batched-matmul dot-op scale-op
   
   ;; Activation functions
   relu tanh-op sigmoid
   sigmoid-stable
   softplus leaky-relu
   gelu silu
   softmax log-softmax
   
   ;; Loss functions
   mse-loss cross-entropy-loss
   binary-cross-entropy-with-logits
   stablemax-cross-entropy-loss

   ;; Reduction operators
   reduce-tensor
   sum-tensor
   product-tensor
   mean-tensor
   
   ;; Utilities
   reshape
   squeeze
   transpose-tensor
   flatten-tensor
   slice-tensor
   rmsnorm conv2d
   l2-normalize cosine-similarity
   make-base-tensor
   compensated-sum
   tensor->list print-tensor
   vector-length-for-dtype
   f32vector-fold
   f64vector-fold
   dsub ssub
   dblit sblit
   dcopy scopy
   )
  
  (import
   scheme
   (chicken base)
   (chicken format)
   (chicken flonum)
   (srfi 1)
   (srfi 4)
   (only (chicken number-vector) subf32vector subf64vector)
   (srfi 69)
   mathh
   yasos
   blas
   )

  ;; Hygienic macro for dtype-based operation dispatch
  (include "with-dtype.scm")

  
  ;;; ==================================================================
  ;;; Tensor interface using YASOS
  ;;; ==================================================================

  ;; Define tensor predicate and operations
  (define-predicate tensor?)
  (define-predicate tensor32?)
  (define-predicate tensor64?)
  
  (define-operation (tensor-data obj))
  (define-operation (tensor-grad obj))
  (define-operation (tensor-shape obj))
  (define-operation (tensor-requires-grad? obj))
  (define-operation (tensor-dtype obj))
  (define-operation (tensor-backward-fn obj))
  (define-operation (tensor-children obj))

  (define-operation (reshape tensor new-shape))
  (define-operation (transpose-tensor tensor axes))
  (define-operation (get-strides tensor))
  
  (define-operation (set-grad! obj grad))
  (define-operation (set-backward-fn! obj fn input-tensors))
  (define-operation (add-to-grad! obj delta))
  
  (define-operation (zero-grad! obj))
  (define-operation (backward! obj))

  ;; Strict/lazy tensor predicates (extend the tensor protocol for
  ;; array-morphisms lazy tensor integration)
  (define-predicate strict-tensor?)
  (define-predicate lazy-tensor?)
  (define-operation (tensor-force obj))           ; lazy -> strict (identity for strict)
  (define-operation (tensor-morphism-value obj))  ; returns morphism or #f
  ;; Returns the underlying morph-variable of a lazy-tensor directly from
  ;; the closure, avoiding any address-keyed hash table lookup.
  (define-operation (lazy-tensor-mv obj))

  ;;; ==================================================================
  ;;; Base tensor implementation
  ;;; ==================================================================

  (define (row-major-strides shape)
    "Row-major strides of SHAPE, in elements."
    (let loop ((dims (reverse shape)) (acc 1) (strides '()))
      (if (null? dims)
          strides
          (loop (cdr dims) (* acc (car dims)) (cons acc strides)))))

  (define (inverse-permutation axes)
    "The permutation that undoes AXES."
    (let ((inv (make-vector (length axes) 0)))
      (let loop ((k 0) (as axes))
        (unless (null? as)
          (vector-set! inv (car as) k)
          (loop (+ k 1) (cdr as))))
      (vector->list inv)))

  (define (permute-tensor-data src shape axes dtype)
    "Copy the row-major array SRC of SHAPE into a new vector whose
     dimension k is dimension (list-ref AXES k) of SRC."
    (let* ((rank (length shape))
           (size (apply * shape))
           (dst (with-dtype dtype (vec size 0.0)))
           (src-strides (row-major-strides shape))
           (out-dims (list->vector (map (lambda (a) (list-ref shape a)) axes)))
           (out-strides (list->vector
                         (map (lambda (a) (list-ref src-strides a)) axes))))
      (cond
       ((= size 0) dst)
       ((and (= rank 2) (equal? axes '(1 0)))
        (let ((rows (car shape)) (cols (cadr shape)))
          (do ((i 0 (+ i 1))) ((= i rows))
            (do ((j 0 (+ j 1))) ((= j cols))
              (with-dtype dtype
                (elt-set! dst (+ (* j rows) i)
                          (elt-ref src (+ (* i cols) j))))))
          dst))
       (else
        ;; Walk the output in row-major order, keeping a counter per
        ;; output dimension and the matching source offset.
        (let ((counter (make-vector rank 0)))
          (let loop ((out 0) (off 0))
            (with-dtype dtype (elt-set! dst out (elt-ref src off)))
            (when (< (+ out 1) size)
              (let carry ((k (- rank 1)) (off off))
                (let ((c (+ (vector-ref counter k) 1)))
                  (if (< c (vector-ref out-dims k))
                      (begin
                        (vector-set! counter k c)
                        (loop (+ out 1) (+ off (vector-ref out-strides k))))
                      (begin
                        (vector-set! counter k 0)
                        (carry (- k 1)
                               (- off (* (- c 1) (vector-ref out-strides k))))))))))
          dst)))))

  (define (make-base-tensor data shape dtype requires-grad?)
    (let ((grad (if requires-grad?
                    (with-dtype dtype
                                (vec (apply * shape) 0.0))
                    #f))
          (backward-fn #f)
          (children '()))  ; store tensor dependencies
    
    (object
     ;; Type predicates
     ((tensor? self) #t)
     ((tensor32? self) (eq? dtype 'f32))
     ((tensor64? self) (eq? dtype 'f64))
     ((strict-tensor? self) #t)
     ((lazy-tensor? self) #f)
     ((tensor-force self) self)
     ((tensor-morphism-value self) #f)
     
     ;; Accessors
     ((tensor-data self) data)
     ((tensor-grad self) grad)
     ((tensor-shape self) shape)
     ((tensor-requires-grad? self) requires-grad?)
     ((tensor-dtype self) dtype)
     ((tensor-backward-fn self) backward-fn)
     ((tensor-children self) children)

     ;; Shape manipulation
     ((reshape self new-shape)
      ;; Reshape tensor (must preserve total number of elements)
      (let ((old-size (apply * shape))
            (new-size (apply * new-shape)))
        (unless (= old-size new-size)
          (error 'reshape 
                 (format #f "Cannot reshape ~A to ~A: size mismatch" 
                         shape new-shape)))
        
        ;; Create new tensor with separate gradient buffer
        (let ((reshaped (make-base-tensor data new-shape dtype requires-grad?)))
     
          (when requires-grad?
            ;; Set up backward function to pass gradients back
            ;; Add self to children so topological sort works!
            (set-backward-fn!
             reshaped
             (lambda ()
               (let ((reshaped-grad (tensor-grad reshaped)))
                 (when reshaped-grad
                   ;; Add reshaped gradient to original gradient
                   ;; They share the same underlying data vector
                   (add-to-grad! self reshaped-grad))))
             (list self)))  ; Register self as dependency
          
     reshaped)))
     
     ((transpose-tensor self axes)
      ;; Transpose tensor dimensions according to axes permutation,
      ;; e.g. (0 2 3 1) maps NCHW to NHWC.  The gradient is sent back
      ;; through the inverse permutation.
      (let* ((new-shape (map (lambda (axis) (list-ref shape axis)) axes))
             (new-data (permute-tensor-data data shape axes dtype))
             (result (make-base-tensor new-data new-shape dtype requires-grad?)))
        (when requires-grad?
          (let ((inverse (inverse-permutation axes)))
            (set-backward-fn!
             result
             (lambda ()
               (let ((g (tensor-grad result)))
                 (when g
                   (add-to-grad! self
                                 (permute-tensor-data g new-shape inverse dtype)))))
             (list self))))
        result))

     ((get-strides self)
      ;; Calculate strides for the current shape
      (reverse
       (cdr (reverse
             (fold (lambda (dim acc)
                     (cons (* dim (car acc)) acc))
                   '(1)
                   (reverse shape))))))
     
     ;; Mutators
     ((set-grad! self new-grad)
      (set! grad new-grad))
     
     ((set-backward-fn! self fn input-tensors)
      ;; input-tensors is a list of tensors this operation depends on
      (set! backward-fn fn)
      (set! children (filter tensor-requires-grad? input-tensors)))
     
     ((add-to-grad! self delta)
      (when grad
        (let ((n (vector-length-for-dtype grad dtype)))
          (with-dtype dtype (axpy! n 1.0 delta grad)))
        ))
     
     ;; Gradient operations
     ((zero-grad! self)
      (when grad
        (let ((n (vector-length-for-dtype grad dtype)))
          (with-dtype dtype
            (do ((i 0 (+ i 1)))
                ((= i n))
              (elt-set! grad i 0.0))))
        ))

     ;; Topological sort backward (delegates to backward-impl!)
     ((backward! self)
      (when requires-grad?
        (when (detect-cycles self)
          (error 'backward!
                 "Computation graph contains cycles - cannot compute gradients"))
        (backward-impl! self)))

     ))
    )

  (define (backward-impl! root)
    "Shared topo-sort backward over any YASOS tensor graph.
     Works for strict tensors, lazy tensors, and mixed graphs."
    (unless (gradient-initialized? (tensor-grad root) (tensor-dtype root))
      (fill-ones! (tensor-grad root) (tensor-dtype root)))
    (let ((visited '())
          (topo-order '()))
      (define (visit node)
        (unless (memq node visited)
          (set! visited (cons node visited))
          (for-each visit (tensor-children node))
          (set! topo-order (cons node topo-order))))
      (visit root)
      (for-each
       (lambda (node)
         (let ((bwd-fn (tensor-backward-fn node)))
           (when bwd-fn (bwd-fn))))
       topo-order)))

  (define (detect-cycles tensor)
    "Returns #t if the computation graph contains cycles, #f otherwise"
    (let ((visiting '())   ; nodes currently on the DFS stack
          (visited  '()))  ; nodes completely processed
      (define (has-cycle? node)
        (cond
         ((memq node visited)  #f)
         ((memq node visiting) #t)
         (else
          (set! visiting (cons node visiting))
          (let ((cycle-found? (any has-cycle? (tensor-children node))))
            (set! visiting (filter (lambda (x) (not (eq? x node))) visiting))
            (set! visited  (cons node visited))
            cycle-found?))))
      (has-cycle? tensor)))
     

  (define (gradient-initialized? grad dtype)
    (and grad
         (let ((n (vector-length-for-dtype grad dtype)))
           (and (> n 0)
                (with-dtype dtype
                            (not (= (elt-ref grad 0) 0.0))))
           ))
    )

  (define (fill-ones! vec dtype)
    (let ((n (vector-length-for-dtype vec dtype)))
      (with-dtype dtype
        (do ((i 0 (+ i 1)))
            ((= i n))
          (elt-set! vec i 1.0))))
    )
  
  ;;; ==================================================================
  ;;; Tensor constructors
  ;;; ==================================================================

  (define (make-tensor32 data shape #!key (requires-grad? #t))
    (make-base-tensor data shape 'f32 requires-grad?))

  (define (make-tensor64 data shape #!key (requires-grad? #t))
    (make-base-tensor data shape 'f64 requires-grad?))

  ;;; ==================================================================
  ;;; Arithmetic operations
  ;;; ==================================================================

  ;; Element-wise addition
  (define (strict-add a b)
    (assert (eq? (tensor-dtype a) (tensor-dtype b)))
    (let* ((dtype (tensor-dtype a))
           (data-a (tensor-data a))
           (data-b (tensor-data b))
           (n (vector-length-for-dtype data-a dtype))
           (result-data (with-dtype dtype (vec n 0.0)))
           (requires-grad? (or (tensor-requires-grad? a)
                               (tensor-requires-grad? b))))
      
      ;; Forward: result = a + b
      (with-dtype
       dtype
         (do ((i 0 (+ i 1)))
             ((= i n))
           (elt-set! result-data i
                     (+ (elt-ref data-a i)
                        (elt-ref data-b i)))))
      
      (let ((result (make-base-tensor result-data (tensor-shape a) dtype requires-grad?)))
        (when requires-grad?
          ;; Pass list of input tensors explicitly
          (set-backward-fn! result
                            (lambda ()
                              (let ((grad-out (tensor-grad result)))
                                (when (tensor-requires-grad? a)
                                  (add-to-grad! a grad-out))
                                (when (tensor-requires-grad? b)
                                  (add-to-grad! b grad-out))))
                            (list a b)))  ; <-- Explicitly pass children
        result)))
  
  ;; Element-wise subtraction
  (define (strict-sub a b)
    (assert (eq? (tensor-dtype a) (tensor-dtype b)))
    (let* ((dtype (tensor-dtype a))
           (data-a (tensor-data a))
           (data-b (tensor-data b))
           (n (vector-length-for-dtype data-a dtype))
           (result-data (with-dtype dtype (vec n 0.0)))
           (requires-grad? (or (tensor-requires-grad? a)
                              (tensor-requires-grad? b))))
      
      ;; Forward: result = a - b
      (with-dtype
       dtype
         (do ((i 0 (+ i 1)))
             ((= i n))
           (elt-set! result-data i
                     (- (elt-ref data-a i)
                        (elt-ref data-b i)))))
      
      (let ((result (make-base-tensor result-data (tensor-shape a) dtype requires-grad?)))
        (when requires-grad?
          (set-backward-fn! result
            (lambda ()
              (let ((grad-out (tensor-grad result)))
                (when (tensor-requires-grad? a)
                  (add-to-grad! a grad-out))
                (when (tensor-requires-grad? b)
                  ;; Negate gradient for subtraction
                  (let ((neg-grad (with-dtype dtype (vec n 0.0))))
                    (with-dtype dtype
                      (axpy! n -1.0 grad-out neg-grad))
                    (add-to-grad! b neg-grad)))))
            (list a b))
          )
        result)))

  ;; Element-wise multiplication
  (define (strict-mul a b)
    (assert (eq? (tensor-dtype a) (tensor-dtype b)))
    (let* ((dtype (tensor-dtype a))
           (data-a (tensor-data a))
           (data-b (tensor-data b))
           (n (vector-length-for-dtype data-a dtype))
           (result-data (with-dtype dtype (vec n 0.0)))
           (requires-grad? (or (tensor-requires-grad? a)
                               (tensor-requires-grad? b))))
      
      ;; Forward: result = a * b (element-wise)
      (with-dtype
       dtype
         (do ((i 0 (+ i 1)))
             ((= i n))
           (elt-set! result-data i
                     (* (elt-ref data-a i)
                        (elt-ref data-b i)))))
      
      (let ((result (make-base-tensor result-data (tensor-shape a) dtype requires-grad?)))
        (when requires-grad?
          (set-backward-fn! result
            (lambda ()
              (let ((grad-out (tensor-grad result)))
                ;; d(a*b)/da = b
                (when (tensor-requires-grad? a)
                  (let ((grad-a (with-dtype dtype (vec n 0.0))))
                    (with-dtype dtype
                       (do ((i 0 (+ i 1)))
                           ((= i n))
                         (elt-set! grad-a i
                                        (* (elt-ref grad-out i)
                                           (elt-ref data-b i)))))
                    (add-to-grad! a grad-a)))
                ;; d(a*b)/db = a
                (when (tensor-requires-grad? b)
                  (let ((grad-b (with-dtype dtype (vec n 0.0))))
                    (with-dtype dtype
                                (do ((i 0 (+ i 1)))
                                    ((= i n))
                                  (elt-set! grad-b i
                                            (* (elt-ref grad-out i)
                                               (elt-ref data-a i)))))
                    (add-to-grad! b grad-b)))))
          (list a b)))
        result)))

  ;; Element-wise division
  (define (div a b)
    "Element-wise division: z = a / b
   Gradients:
     dL/da = dL/dz * (1/b)
     dL/db = dL/dz * (-a/b^2)"
  
    (assert (eq? (tensor-dtype a) (tensor-dtype b)))
  
    (let* ((dtype (tensor-dtype a))
           (data-a (tensor-data a))
           (data-b (tensor-data b))
           (n (vector-length-for-dtype data-a dtype))
           (result-data (with-dtype dtype (vec n 0.0)))
           (requires-grad? (or (tensor-requires-grad? a)
                               (tensor-requires-grad? b))))
    
      ;; Check for shapes match
      (unless (equal? (tensor-shape a) (tensor-shape b))
        (error 'div "Shape mismatch: cannot divide tensors with different shapes"))
    
      ;; Forward: result = a / b (element-wise)
      (with-dtype dtype
                  (do ((i 0 (+ i 1)))
                      ((= i n))
                    (let ((b-val (elt-ref data-b i)))
                      (when (= b-val 0.0)
                        (error 'div "Division by zero"))
                      (elt-set! result-data i
                                (/ (elt-ref data-a i) b-val)))))
      
      (let ((result (make-base-tensor result-data (tensor-shape a) dtype requires-grad?)))
        (when requires-grad?
          (set-backward-fn!
           result
           (lambda ()
             (let ((grad-out (tensor-grad result)))
               
               ;; Gradient w.r.t. a: dL/da = dL/dz * (1/b)
               (when (tensor-requires-grad? a)
                 (let ((grad-a (with-dtype dtype (vec n 0.0))))
                   (with-dtype dtype
                               (do ((i 0 (+ i 1)))
                                   ((= i n))
                                 (elt-set! grad-a i
                                           (/ (elt-ref grad-out i)
                                              (elt-ref data-b i)))))
                   (add-to-grad! a grad-a)))
               
               ;; Gradient w.r.t. b: dL/db = dL/dz * (-a/b^2)
               (when (tensor-requires-grad? b)
                 (let ((grad-b (with-dtype dtype (vec n 0.0))))
                   (with-dtype dtype
                               (do ((i 0 (+ i 1)))
                                   ((= i n))
                                 (let ((b-val (elt-ref data-b i)))
                                   (elt-set! grad-b i
                                             (* (elt-ref grad-out i)
                                                (- (/ (elt-ref data-a i)
                                                      (* b-val b-val))))))))
                   (add-to-grad! b grad-b)))))
           (list a b)))
        result)))


  (define (safe-div a b #!key (epsilon 1e-8))
    "Safe division: a / (b + epsilon) to avoid division by zero"
  
    (let* ((dtype (tensor-dtype b))
           (data-b (tensor-data b))
           (n (vector-length-for-dtype data-b dtype))
           (b-safe-data (with-dtype dtype (vec n 0.0))))
      
      ;; Add epsilon to b
      (with-dtype dtype
         (do ((i 0 (+ i 1)))
             ((= i n))
           (elt-set! b-safe-data i
                     (+ (elt-ref data-b i) epsilon))))
      
      ;; Create safe denominator tensor
      (let ((b-safe (make-base-tensor b-safe-data 
                                      (tensor-shape b)
                                      dtype
                                      (tensor-requires-grad? b))))
        ;; Perform safe division
        (div a b-safe))))
  
  
  ;;; ==================================================================
  ;;; BLAS Operations
  ;;; ==================================================================

  ;; Matrix multiplication: C = A @ B
  ;; A: (m, k), B: (k, n), C: (m, n)
  (define (strict-matmul-op a b)
    (assert (eq? (tensor-dtype a) (tensor-dtype b)))
  
    (let* ((dtype (tensor-dtype a))
           (shape-a (tensor-shape a))
           (shape-b (tensor-shape b))
           (data-a (tensor-data a))
           (data-b (tensor-data b))
           (requires-grad? (or (tensor-requires-grad? a)
                               (tensor-requires-grad? b))))
      
      ;; Determine dimensions based on shapes
      (let* ((is-a-matrix? (= (length shape-a) 2))
             (is-b-matrix? (= (length shape-b) 2))
             (is-b-vector? (= (length shape-b) 1))
             
             ;; Extract dimensions
             (m (if is-a-matrix? (car shape-a) 1))
             (k (if is-a-matrix? (cadr shape-a) (car shape-a)))
             (n (if is-b-vector? 1 (if is-b-matrix? (cadr shape-b) 1)))
             
             ;; Check compatibility
             (k-b (if is-b-vector? (car shape-b) (car shape-b))))
        
        (unless (= k k-b)
        (error 'matmul-op 
               (format #f "Incompatible dimensions: (~A,~A) @ (~A,~A)" 
                       m k k-b n)))
      
      ;; Create result
      (let* ((result-shape (if is-b-vector? (list m) (list m n)))
             (result-size (* m n))
             (result-data (case dtype
                           ((f32) (make-f32vector result-size 0.0))
                           ((f64) (make-f64vector result-size 0.0)))))
        
        ;; Forward pass
        (cond
         ;; Case 1: Matrix @ Matrix using GEMM
         ((and is-a-matrix? is-b-matrix?)
          (with-dtype dtype
            (gemm! RowMajor NoTrans NoTrans 
                   m n k 
                   1.0 data-a      ; A: m*k, lda=k
                   data-b          ; B: k*n, ldb=n
                   0.0 result-data
                   lda: k
                   ldb: n
                   ldc: n)) ; C: m*n, ldc=n
          )
         
         ;; Case 2: Matrix @ Vector using GEMV
         ((and is-a-matrix? is-b-vector?)
          (with-dtype dtype
            (gemv! RowMajor NoTrans m k 
                   1.0 data-a data-b 
                   0.0 result-data))
          )
         
         ;; Case 3: Vector @ Matrix (treat as 1×k @ k×n)
         ((and (not is-a-matrix?) is-b-matrix?)
          (with-dtype dtype
            (gemv! RowMajor Trans n k 
                   1.0 data-b data-a 
                   0.0 result-data))
          )
         
         ;; Case 4: Vector @ Vector (dot product)
         (else
          (let ((dot-result (with-dtype dtype
                                        (dot k data-a data-b))))
            (with-dtype dtype
             (elt-set! result-data 0 dot-result)))
          ))
        
        ;; Create result tensor
        (let ((result (make-base-tensor result-data result-shape dtype requires-grad?)))
          (when requires-grad?
            (set-backward-fn! result
              (lambda ()
                (let ((grad-out (tensor-grad result)))
                  
                  ;; Gradient w.r.t. A: dL/dA = dL/dC @ B^T
                  (when (tensor-requires-grad? a)
                    (let ((grad-a (with-dtype dtype (vec (* m k) 0.0))))
                      
                      (cond
                       ;; Matrix @ Matrix case
                       ((and is-a-matrix? is-b-matrix?)
                        ;; dL/dA = dL/dC @ B^T
                        ;; (m×n) @ (n×k) = (m×k)
                        (with-dtype dtype
                          (gemm! RowMajor NoTrans Trans
                                 m k n
                                 1.0 grad-out      ; dL/dC: m*n
                                 data-b            ; B: k*n (transposed)
                                 0.0 grad-a
                                 lda: n
                                 ldb: n
                                 ldc: k))      ; dL/dA: m*k
                        )
                       ;; Matrix @ Vector case
                       ((and is-a-matrix? is-b-vector?)
                        ;; dL/dA = dL/dC ⊗ B (outer product)
                        ;; Each row i of dL/dA = (dL/dC)[i] * B
                        (with-dtype
                         dtype
                         (do ((i 0 (+ i 1)))
                             ((= i m))
                           (let ((scale (elt-ref grad-out i)))
                             (do ((j 0 (+ j 1)))
                                 ((= j k))
                               (elt-set! grad-a (+ (* i k) j)
                                         (* scale (elt-ref data-b j)))))))
                        )
                       
                       ;; Vector @ Matrix case
                       ((and (not is-a-matrix?) is-b-matrix?)
                        ;; dL/dA = B @ dL/dC (vector result)
                        (with-dtype dtype
                          (gemv! RowMajor NoTrans k n
                                 1.0 data-b grad-out
                                 0.0 grad-a))
                        )
                       
                       ;; Vector @ Vector (dot product)
                       (else
                        ;; dL/dA = dL/dC * B (element-wise)
                        (let ((scale (with-dtype dtype
                                                (elt-ref grad-out 0))))
                          (with-dtype dtype
                            (do ((i 0 (+ i 1)))
                                ((= i k))
                              (elt-set! grad-a i
                                        (* scale (elt-ref data-b i))))))
                        ))
                      
                      (add-to-grad! a grad-a)))
                  
                  ;; Gradient w.r.t. B: dL/dB = A^T @ dL/dC
                  (when (tensor-requires-grad? b)
                    (let ((grad-b (with-dtype dtype (vec (* k n) 0.0))))
                      
                      (cond
                       ;; Matrix @ Matrix case
                       ((and is-a-matrix? is-b-matrix?)
                        ;; dL/dB = A^T @ dL/dC
                        ;; (k×m) @ (m×n) = (k×n)
                        (with-dtype dtype
                          (gemm! RowMajor Trans NoTrans
                                 k n m
                                 1.0 data-a        ; A: m*k (transposed)
                                 grad-out          ; dL/dC: m*n
                                 0.0 grad-b
                                 lda: k
                                 ldb: n
                                 ldc: n))      ; dL/dB: k×n
                        )
                       
                       ;; Matrix @ Vector case
                       ((and is-a-matrix? is-b-vector?)
                        ;; dL/dB = A^T @ dL/dC
                        ;; (k×m) @ (m×1) = (k×1)
                        (with-dtype dtype
                          (gemv! RowMajor Trans m k
                                 1.0 data-a grad-out
                                 0.0 grad-b))
                        )
                       
                       ;; Vector @ Matrix case
                       ((and (not is-a-matrix?) is-b-matrix?)
                        ;; dL/dB = A ⊗ dL/dC (outer product)
                        ;; Result is k×n matrix
                        (with-dtype dtype
                                    (do ((i 0 (+ i 1)))
                                        ((= i k))
                                      (let ((a-val (elt-ref data-a i)))
                                        (do ((j 0 (+ j 1)))
                                            ((= j n))
                                          (elt-set! grad-b (+ (* i n) j)
                                                    (* a-val (elt-ref grad-out j)))))))
                        )
                       
                       ;; Vector @ Vector (dot product)
                       (else
                        ;; dL/dB = dL/dC * A
                        (let ((scale (with-dtype dtype
                                                 (elt-ref grad-out 0))))
                          (with-dtype dtype
                            (do ((i 0 (+ i 1)))
                                ((= i k))
                              (elt-set! grad-b i
                                        (* scale (elt-ref data-a i)))))
                          ))
                       )
                      (add-to-grad! b grad-b)))))
              (list a b)))
          result)))))


  ;; Scalar multiplication
  (define (strict-scale-op tensor scalar)
    (let* ((dtype (tensor-dtype tensor))
           (data (tensor-data tensor))
           (n (vector-length-for-dtype data dtype))
           (result-data (with-dtype dtype (vec n 0.0)))
           (requires-grad? (tensor-requires-grad? tensor)))
      
      ;; Forward: copy and scale
      (with-dtype dtype
                  (do ((i 0 (+ i 1)))
                      ((= i n))
                    (elt-set! result-data i (elt-ref data i)))
                  (scal! n scalar result-data))
      
      (let ((result (make-base-tensor result-data (tensor-shape tensor) dtype requires-grad?)))
        (when requires-grad?
          (set-backward-fn! result
            (lambda ()
              (let ((grad-out (tensor-grad result))
                    (grad-scaled (with-dtype dtype (vec n 0.0))))

                (with-dtype dtype
                            (axpy! n scalar grad-out grad-scaled))
                (add-to-grad! tensor grad-scaled)))
            (list tensor)))
        result)))

  (define (dot-op a b)
    "Dot product (inner product): scalar = a . b
     Uses BLAS sdot/ddot for efficient computation.
     Gradients:
     dL/da = dL/dscalar * b
     dL/db = dL/dscalar * a"
  
    (assert (eq? (tensor-dtype a) (tensor-dtype b)))
  
  (let* ((dtype (tensor-dtype a))
         (shape-a (tensor-shape a))
         (shape-b (tensor-shape b))
         (data-a (tensor-data a))
         (data-b (tensor-data b))
         (requires-grad? (or (tensor-requires-grad? a)
                             (tensor-requires-grad? b))))
    
    (unless (and (= (length shape-a) 1)
                 (= (length shape-b) 1))
      (error 'dot-op "Both tensors must be 1D vectors"))
    
    (let ((n-a (car shape-a))
          (n-b (car shape-b)))
      (unless (= n-a n-b)
        (error 'dot-op 
               (format #f "Vector length mismatch: ~A vs ~A" n-a n-b)))
      
      (let* ((n n-a)
             (dot-result (with-dtype dtype (dot n data-a data-b)))
             (result-data (with-dtype dtype (vec0 dot-result))))
        
        (let ((result (make-base-tensor result-data '(1) dtype requires-grad?)))
          (when requires-grad?
            (set-backward-fn! result
              (lambda ()
                (let* ((grad-out (tensor-grad result))
                       (grad-scalar (with-dtype dtype
                                      (elt-ref grad-out 0))))
                  
                  ;; Gradient w.r.t. a: use BLAS for efficiency
                  (when (tensor-requires-grad? a)
                    (let ((grad-a (with-dtype dtype (vec n 0.0))))
                      ;; Copy b to grad-a, then scale by grad-scalar
                      (with-dtype
                       dtype
                       (copy-to grad-a data-b)
                       (scal! n grad-scalar grad-a))
                      (add-to-grad! a grad-a)))
                  
                  ;; Gradient w.r.t. b: use BLAS for efficiency
                  (when (tensor-requires-grad? b)
                    (let ((grad-b (with-dtype dtype (vec n))))
                      ;; Copy a to grad-b, then scale by grad-scalar
                      (with-dtype
                       dtype
                       (copy-to grad-b data-a)
                       (scal! n grad-scalar grad-b))
                      (add-to-grad! b grad-b)))))
              (list a b)))
          result)))))
  
  ;;; ==================================================================
  ;;; Convolution Operations
  ;;; ==================================================================
  
  ;; im2col: Convert image to column matrix for convolution
  (define (im2col input kernel-h kernel-w stride-h stride-w pad-h pad-w)
    "Convert image tensor to column matrix.
   Input shape: (C, H, W)
   Output shape: (C*KH*KW, OH*OW) where OH, OW are output dims"
  
    (let* ((dtype (tensor-dtype input))
           (ishape (tensor-shape input))
           (C (car ishape))
           (H (cadr ishape))
           (W (caddr ishape))
           (data (tensor-data input))
         
           ;; Output dimensions
           (OH (+ 1 (quotient (+ H (* 2 pad-h) (- kernel-h)) stride-h)))
           (OW (+ 1 (quotient (+ W (* 2 pad-w) (- kernel-w)) stride-w)))

           ;; Column matrix dimensions
           (col-height (* C kernel-h kernel-w))
           (col-width (* OH OW))
           
           (col-data (with-dtype dtype (vec (* col-height col-width) 0.0)))
           )
    
      ;; Fill column matrix
      (do ((c 0 (+ c 1)))
          ((= c C))
        (do ((kh 0 (+ kh 1)))
            ((= kh kernel-h))
          (do ((kw 0 (+ kw 1)))
              ((= kw kernel-w))
            
            ;; Current position in output column
            (let ((col-row (+ (* c kernel-h kernel-w)
                              (* kh kernel-w)
                              kw)))
            
              (do ((oh 0 (+ oh 1)))
                  ((= oh OH))
                (do ((ow 0 (+ ow 1)))
                    ((= ow OW))
                
                  ;; Corresponding position in input
                  (let* ((ih (+ (* oh stride-h) kh (- pad-h)))
                         (iw (+ (* ow stride-w) kw (- pad-w)))
                         (col-col (+ (* oh OW) ow))
                         (col-idx (+ (* col-row col-width) col-col)))
                    
                    ;; Copy value (with padding check)
                    (if (and (>= ih 0) (< ih H)
                             (>= iw 0) (< iw W))
                        (let ((input-idx (+ (* c H W)
                                            (* ih W)
                                            iw)))
                          (with-dtype dtype
                            (elt-set! col-data col-idx
                                      (elt-ref data input-idx)))
                          )
                        ;; Padding: value is already 0
                        #f))))))))
      
      (make-base-tensor col-data 
                        (list col-height col-width)
                        dtype
                        (tensor-requires-grad? input))
      ))

  ;; col2im: Reverse of im2col (for backward pass)
  (define (col2im col C H W kernel-h kernel-w stride-h stride-w pad-h pad-w)
    "Convert column matrix back to image tensor.
   Input shape: (C*KH*KW, OH*OW)
   Output shape: (C, H, W)"
  
    (let* ((dtype (tensor-dtype col))
           (col-shape (tensor-shape col))
           (col-data (tensor-data col))
           
           ;; Output dimensions
           (OH (+ 1 (quotient (+ H (* 2 pad-h) (- kernel-h)) stride-h)))
           (OW (+ 1 (quotient (+ W (* 2 pad-w) (- kernel-w)) stride-w)))
           (col-width (* OH OW))
           
           (img-data (with-dtype dtype (vec (* C H W) 0.0))))
            
      ;; Accumulate values from column matrix
      (do ((c 0 (+ c 1)))
          ((= c C))
        (do ((kh 0 (+ kh 1)))
            ((= kh kernel-h))
          (do ((kw 0 (+ kw 1)))
              ((= kw kernel-w))
            
            (let ((col-row (+ (* c kernel-h kernel-w)
                              (* kh kernel-w)
                              kw)))
              
              (do ((oh 0 (+ oh 1)))
                  ((= oh OH))
                (do ((ow 0 (+ ow 1)))
                    ((= ow OW))
                  
                  (let* ((ih (+ (* oh stride-h) kh (- pad-h)))
                         (iw (+ (* ow stride-w) kw (- pad-w)))
                         (col-col (+ (* oh OW) ow))
                         (col-idx (+ (* col-row col-width) col-col)))
                    
                    ;; Accumulate value (with bounds check)
                    (when (and (>= ih 0) (< ih H)
                               (>= iw 0) (< iw W))
                      (let ((img-idx (+ (* c H W)
                                        (* ih W)
                                        iw)))
                        (with-dtype dtype
                          (elt-set! img-data img-idx
                                    (+ (elt-ref img-data img-idx)
                                       (elt-ref col-data col-idx))))
                        
                        )))))))))
    
      (make-base-tensor img-data 
                        (list C H W)
                        dtype
                        (tensor-requires-grad? col))
      )
    )


  (define (compensated-sum dtype vec start end)
    "Compute sum of vector elements from start to end using compensated summation."
    (with-dtype dtype
                (let loop ((i start) (sum 0.0) (c 0.0))
                  (if (= i end)
                      sum
                      (let* ((y (- (elt-ref vec i) c))   ; Subtract compensation
                             (t (+ sum y))                      ; New sum
                             (new-c (- (- t sum) y)))           ; Update compensation
                        (loop (+ i 1) t new-c))))))
  

  (define (compute-conv2d-output-size input-size kernel-size stride padding)
    "Compute output size for conv2d operation.
     Returns output size or #f if invalid (≤ 0).
   
     Formula: out = floor((in + 2*pad - kernel) / stride) + 1"
    (let ((raw-output (+ 1 (quotient (+ input-size (* 2 padding) (- kernel-size))
                                     stride))))
      (if (<= raw-output 0)
          #f
          raw-output)))
  
  (define (validate-conv2d-dimensions input-shape kernel-size stride padding layer-name)
    "Validate that conv2d won't produce invalid dimensions.
     Raises error with helpful message if dimensions would collapse."
  
    (let* ((ndim (length input-shape))
           ;; Extract spatial dimensions based on input format
           (spatial-dims (cond
                          ((= ndim 3) (cdr input-shape))      ;; (C, H, W)
                          ((= ndim 4) (cddr input-shape))     ;; (N, C, H, W)
                          (else #f))))
      
      (when spatial-dims
        (let ((H (car spatial-dims))
              (W (cadr spatial-dims)))
          
          ;; Compute output dimensions
          (let ((out-H (compute-conv2d-output-size H kernel-size stride padding))
                (out-W (compute-conv2d-output-size W kernel-size stride padding)))
            
            ;; Check if dimensions collapsed
            (unless (and out-H out-W (> out-H 0) (> out-W 0))
              (error 'conv2d
                     (format #f "~AConv2D output dimensions would be invalid!
  Input spatial size: ~Ax~A
  Kernel size: ~Ax~A, Stride: ~A, Padding: ~A
  Computed output: ~Ax~A
  
  Minimum input size for this configuration: ~Ax~A
  
  Suggestion: Use larger input images or modify network architecture for small images."
                             (if layer-name (format #f "[~A] " layer-name) "")
                             H W
                             kernel-size kernel-size stride padding
                             (or out-H 0) (or out-W 0)
                             ;; Calculate minimum size
                             (+ (* stride (- kernel-size 1)) (- kernel-size (* 2 padding)))
                             (+ (* stride (- kernel-size 1)) (- kernel-size (* 2 padding)))))))))))
  
  
  (define (conv2d input weight bias 
                  #!key 
                  (stride 1)
                  (padding 0))
  "2D Convolution operation with batch support.
   
   Input shapes:
     3D: (Cin, H, W) - single image
     4D: (N, Cin, H, W) - batched images
   Weight shape: (Cout, Cin, KH, KW)
   Bias shape: (Cout,)
   
   Output shapes:
     3D: (Cout, OH, OW)
     4D: (N, Cout, OH, OW)"
  
  (assert (eq? (tensor-dtype input) (tensor-dtype weight)))

  
  (let* ((dtype (tensor-dtype input))
         (ishape (tensor-shape input))
         (wshape (tensor-shape weight))
         (ndim (length ishape))
         (requires-grad? (or (tensor-requires-grad? input)
                             (tensor-requires-grad? weight)
                             (and bias (tensor-requires-grad? bias)))))
    
    (cond
     ;; Case 1: 3D input (single image)
     ((= ndim 3)
      (let* ((Cin (car ishape))
             (H (cadr ishape))
             (W (caddr ishape))
             (Cout (car wshape))
             (Cin-w (cadr wshape))
             (KH (caddr wshape))
             (KW (cadddr wshape))
             (stride-h stride)
             (stride-w stride)
             (pad-h padding)
             (pad-w padding)
             (OH (+ 1 (quotient (+ H (* 2 pad-h) (- KH)) stride-h)))
             (OW (+ 1 (quotient (+ W (* 2 pad-w) (- KW)) stride-w))))
        
        (unless (= Cin Cin-w)
          (error 'conv2d "Input channels mismatch"))
        
        (validate-conv2d-dimensions (tensor-shape input) 
                                    KH stride-h pad-h
                                    "conv2d")
        
        ;; Use existing single-image im2col implementation
        (let* ((col (im2col input KH KW stride-h stride-w pad-h pad-w))
               (col-data (tensor-data col))
               (weight-data (tensor-data weight))
               (weight-rows Cout)
               (weight-cols (* Cin KH KW))
               (output-data (with-dtype dtype (vec (* Cout OH OW) 0.0))))
          
          (with-dtype dtype
            (gemm! RowMajor NoTrans NoTrans
                   weight-rows (* OH OW) weight-cols
                   1.0 weight-data col-data 
                   0.0 output-data
                   lda: weight-cols
                   ldb: (* OH OW)
                   ldc: (* OH OW)))
          
          ;; Add bias if provided
          (when bias
            (let ((bias-data (tensor-data bias)))
              (with-dtype dtype
                (do ((cout 0 (+ cout 1)))
                    ((= cout Cout))
                  (let ((b (elt-ref bias-data cout)))
                    (do ((i 0 (+ i 1)))
                        ((= i (* OH OW)))
                      (let ((idx (+ (* cout OH OW) i)))
                        (elt-set! output-data idx
                                 (+ (elt-ref output-data idx) b)))))))))
          
          (let ((result (make-base-tensor output-data 
                                         (list Cout OH OW)
                                         dtype
                                         requires-grad?)))
            
            (when requires-grad?
              (set-backward-fn! result
                (lambda ()
                  (let ((grad-out (tensor-grad result)))
                    
                    ;; Gradient w.r.t. input
                    (when (tensor-requires-grad? input)
                      (let ((grad-col-data (with-dtype dtype (vec (* weight-cols OH OW) 0.0))))
                        (with-dtype dtype
                          (gemm! RowMajor Trans NoTrans
                                 weight-cols (* OH OW) weight-rows
                                 1.0 weight-data grad-out 
                                 0.0 grad-col-data
                                 lda: weight-cols
                                 ldb: (* OH OW)
                                 ldc: (* OH OW)))
                        
                        (let* ((grad-col (make-base-tensor grad-col-data
                                                          (list weight-cols (* OH OW))
                                                          dtype #f))
                               (grad-input (col2im grad-col Cin H W 
                                                   KH KW stride-h stride-w pad-h pad-w)))
                          (add-to-grad! input (tensor-data grad-input)))))
                    
                    ;; Gradient w.r.t. weight
                    (when (tensor-requires-grad? weight)
                      (let ((grad-weight-data (with-dtype dtype (vec (* Cout weight-cols) 0.0))))
                        (with-dtype dtype
                          (gemm! RowMajor NoTrans Trans
                                 weight-rows weight-cols (* OH OW)
                                 1.0 grad-out col-data 
                                 0.0 grad-weight-data
                                 lda: (* OH OW)
                                 ldb: (* OH OW)
                                 ldc: weight-cols))
                        (add-to-grad! weight grad-weight-data)))
                    
                    ;; Gradient w.r.t. bias
                    (when (and bias (tensor-requires-grad? bias))
                      (let ((grad-bias-data (with-dtype dtype (vec Cout 0.0))))
                        (with-dtype dtype
                          (do ((cout 0 (+ cout 1)))
                              ((= cout Cout))
                            (let ((start-idx (* cout OH OW))
                                  (end-idx (* (+ cout 1) OH OW)))
                              (let ((sum (compensated-sum dtype grad-out start-idx end-idx)))
                                (elt-set! grad-bias-data cout sum)))))
                        (add-to-grad! bias grad-bias-data)))))
                
                (if bias
                    (list input weight bias)
                    (list input weight))))
            
            result))))
     
     ;; Case 2: 4D input (batched images)
     ((= ndim 4)
      (let* ((N (car ishape))
             (Cin (cadr ishape))
             (H (caddr ishape))
             (W (cadddr ishape))
             (Cout (car wshape))
             (Cin-w (cadr wshape))
             (KH (caddr wshape))
             (KW (cadddr wshape))
             (stride-h stride)
             (stride-w stride)
             (pad-h padding)
             (pad-w padding)
             (OH (+ 1 (quotient (+ H (* 2 pad-h) (- KH)) stride-h)))
             (OW (+ 1 (quotient (+ W (* 2 pad-w) (- KW)) stride-w))))
        
        (unless (= Cin Cin-w)
          (error 'conv2d "Input channels mismatch"))
        
        (validate-conv2d-dimensions (tensor-shape input) 
                                    KH stride-h pad-h
                                    "conv2d")
        
        (let ((output-data (with-dtype dtype (vec (* N Cout OH OW) 0.0)))
              (all-cols-data (with-dtype dtype (vec (* N Cin KH KW OH OW) 0.0))))
          
          ;; Process each image in batch
          (with-dtype dtype
            (do ((n 0 (+ n 1)))
                ((= n N))
              
              (let ((input-offset (* n Cin H W))
                    (output-offset (* n Cout OH OW))
                    (col-offset (* n Cin KH KW OH OW)))
                
                ;; Extract single image
                (let* ((img-data (vec (* Cin H W) 0.0)))
                  (copy-to img-data (tensor-data input) 
                           Xoffset: input-offset size: (* Cin H W))
                  
                  (let ((img (make-base-tensor img-data (list Cin H W) dtype #f)))
                    
                    ;; im2col for this image
                    (let* ((col (im2col img KH KW stride-h stride-w pad-h pad-w))
                           (col-data (tensor-data col))
                           (weight-data (tensor-data weight)))
                      
                      ;; Store col for backward pass
                      (copy-to all-cols-data col-data Yoffset: col-offset 
                               size: (* Cin KH KW OH OW))
                      
                      ;; Convolve: output[n] = weight @ col
                      (let ((img-output (vec (* Cout OH OW) 0.0)))
                        (gemm! RowMajor NoTrans NoTrans
                               Cout (* OH OW) (* Cin KH KW)
                               1.0 weight-data col-data
                               0.0 img-output
                               lda: (* Cin KH KW)
                               ldb: (* OH OW)
                               ldc: (* OH OW))
                        
                        ;; Add bias if provided
                        (when bias
                          (let ((bias-data (tensor-data bias)))
                            (do ((cout 0 (+ cout 1)))
                                ((= cout Cout))
                              (let ((b (elt-ref bias-data cout)))
                                (do ((i 0 (+ i 1)))
                                    ((= i (* OH OW)))
                                  (let ((idx (+ (* cout OH OW) i)))
                                    (elt-set! img-output idx
                                             (+ (elt-ref img-output idx) b))))))))
                        
                        ;; Copy to output
                        (copy-to output-data img-output Yoffset: output-offset 
                                 size: (* Cout OH OW)))))))))
          
          (let ((result (make-base-tensor output-data
                                         (list N Cout OH OW)
                                         dtype
                                         requires-grad?)))
            
            (when requires-grad?
              (set-backward-fn! result
                (lambda ()
                  (let ((grad-out (tensor-grad result)))
                    
                    ;; Gradient w.r.t. input
                    (when (tensor-requires-grad? input)
                      (let ((grad-input-data (with-dtype dtype (vec (* N Cin H W) 0.0))))
                        
                        (with-dtype dtype
                          (do ((n 0 (+ n 1)))
                              ((= n N))
                            
                            (let ((output-offset (* n Cout OH OW))
                                  (input-offset (* n Cin H W))
                                  (weight-data (tensor-data weight)))
                              
                              ;; Extract gradient for this image
                              (let ((grad-img-out (vec (* Cout OH OW) 0.0)))
                                (copy-to grad-img-out grad-out 
                                         Xoffset: output-offset size: (* Cout OH OW))
                                
                                ;; grad_col = weight^T @ grad_out
                                (let ((grad-col-data (vec (* Cin KH KW OH OW) 0.0)))
                                  (gemm! RowMajor Trans NoTrans
                                         (* Cin KH KW) (* OH OW) Cout
                                         1.0 weight-data grad-img-out
                                         0.0 grad-col-data
                                         lda: (* Cin KH KW)
                                         ldb: (* OH OW)
                                         ldc: (* OH OW))
                                  
                                  ;; col2im
                                  (let* ((grad-col (make-base-tensor grad-col-data
                                                                    (list (* Cin KH KW) (* OH OW))
                                                                    dtype #f))
                                         (grad-img (col2im grad-col Cin H W
                                                          KH KW stride-h stride-w pad-h pad-w)))
                                    (copy-to grad-input-data (tensor-data grad-img)
                                             Yoffset: input-offset size: (* Cin H W))))))))
                        
                        (add-to-grad! input grad-input-data)))
                    
                    ;; Gradient w.r.t. weight (accumulate across batch)
                    (when (tensor-requires-grad? weight)
                      (let ((grad-weight-data (with-dtype dtype (vec (* Cout Cin KH KW) 0.0))))
                        
                        (with-dtype dtype
                          (do ((n 0 (+ n 1)))
                              ((= n N))
                            
                            (let ((output-offset (* n Cout OH OW))
                                  (col-offset (* n Cin KH KW OH OW)))
                              
                              ;; Extract gradient and col for this image
                              (let ((grad-img-out (vec (* Cout OH OW) 0.0))
                                    (col-data (vec (* Cin KH KW OH OW) 0.0)))
                                (copy-to grad-img-out grad-out
                                         Xoffset: output-offset size: (* Cout OH OW))
                                (copy-to col-data all-cols-data
                                         Xoffset: col-offset size: (* Cin KH KW OH OW))
                                
                                ;; Accumulate: grad_weight += grad_out @ col^T
                                (gemm! RowMajor NoTrans Trans
                                       Cout (* Cin KH KW) (* OH OW)
                                       1.0 grad-img-out col-data
                                       1.0 grad-weight-data
                                       lda: (* OH OW)
                                       ldb: (* OH OW)
                                       ldc: (* Cin KH KW))))))
                        
                        (add-to-grad! weight grad-weight-data)))
                    
                    ;; Gradient w.r.t. bias (sum across batch and spatial dims)
                    (when (and bias (tensor-requires-grad? bias))
                      (let ((grad-bias-data (with-dtype dtype (vec Cout 0.0))))
                        
                        (with-dtype dtype
                          (do ((n 0 (+ n 1)))
                              ((= n N))
                            (do ((cout 0 (+ cout 1)))
                                ((= cout Cout))
                              (let ((start-idx (+ (* n Cout OH OW) (* cout OH OW)))
                                    (end-idx (+ (* n Cout OH OW) (* (+ cout 1) OH OW))))
                                (let ((sum (compensated-sum dtype grad-out start-idx end-idx)))
                                  (elt-set! grad-bias-data cout
                                           (+ (elt-ref grad-bias-data cout) sum)))))))
                        
                        (add-to-grad! bias grad-bias-data)))))
                
                (if bias
                    (list input weight bias)
                    (list input weight))))
            
            result))))
     
     (else
      (error 'conv2d 
             (format #f "conv2d only supports 3D or 4D inputs, got ~AD" ndim))))))
  
  ;;; ==================================================================
  ;;; Activation Functions
  ;;; ==================================================================

  ;; ReLU activation
  (define (strict-relu tensor)
    (let* ((dtype (tensor-dtype tensor))
           (data (tensor-data tensor))
           (n (vector-length-for-dtype data dtype))
           (result-data (with-dtype dtype (vec n 0.0)))
           (requires-grad? (tensor-requires-grad? tensor)))
      
      ;; Forward: max(0, x)
      (with-dtype dtype
         (do ((i 0 (+ i 1)))
             ((= i n))
           (elt-set! result-data i
                     (max 0.0 (elt-ref data i)))))
      
      (let ((result (make-base-tensor result-data (tensor-shape tensor) dtype requires-grad?)))
        (when requires-grad?
          (set-backward-fn! result
            (lambda ()
              (let ((grad-out (tensor-grad result))
                    (grad-in (with-dtype dtype (vec n 0.0))))

                ;; Gradient is 1 where x > 0, else 0
                (with-dtype dtype
                   (do ((i 0 (+ i 1)))
                       ((= i n))
                     (elt-set! grad-in i
                                    (if (> (elt-ref data i) 0.0)
                                        (elt-ref grad-out i)
                                        0.0))))

                (add-to-grad! tensor grad-in)))
             (list tensor)))
        result)))

  (define (strict-tanh-op tensor)
  "Element-wise hyperbolic tangent: tanh(x) = (e^x - e^-x)/(e^x + e^-x)
   Gradient: d/dx tanh(x) = 1 - tanh^2(x) = sech^2(x)"
  
  (let* ((dtype (tensor-dtype tensor))
         (data (tensor-data tensor))
         (n (vector-length-for-dtype data dtype))
         (result-data (with-dtype dtype (vec n 0.0)))
         (requires-grad? (tensor-requires-grad? tensor)))
    
    ;; Forward: apply tanh element-wise
    (with-dtype dtype
                (do ((i 0 (+ i 1)))
                    ((= i n))
                  (elt-set! result-data i
                            (fptanh (elt-ref data i)))))
    
    (let ((result (make-base-tensor result-data (tensor-shape tensor) dtype requires-grad?)))
      (when requires-grad?
        (set-backward-fn! result
          (lambda ()
            ;; Gradient: (1 - tanh^2(x)) * grad_out
            (let ((grad-out (tensor-grad result))
                  (grad-in (with-dtype dtype (vec n 0.0))))
              
              (with-dtype dtype
                 (do ((i 0 (+ i 1)))
                     ((= i n))
                   (let ((tanh-val (elt-ref result-data i)))
                     (elt-set! grad-in i
                                    (* (elt-ref grad-out i)
                                       (- 1.0 (* tanh-val tanh-val)))))))
              
              (add-to-grad! tensor grad-in)))
          (list tensor)))
      result)))

  ;; ==================================================================
  ;; Sigmoid (Logistic) Operation
  ;; ==================================================================
  
  (define (strict-sigmoid tensor)
    "Element-wise sigmoid: sigm(x) = 1 / (1 + e^-x)
     Gradient: d/dx sigm(x) = sigm(x) * (1 - sigm(x))"
    
  (let* ((dtype (tensor-dtype tensor))
         (data (tensor-data tensor))
         (n (vector-length-for-dtype data dtype))
         (result-data (with-dtype dtype (vec n 0.0)))
         (requires-grad? (tensor-requires-grad? tensor)))
    
    ;; Forward: apply sigmoid element-wise
    (with-dtype dtype
                (do ((i 0 (+ i 1)))
                    ((= i n))
                  (let ((x (elt-ref data i)))
                    (elt-set! result-data i
                                    (/ 1.0 (+ 1.0 (exp (- x))))))))
    
    (let ((result (make-base-tensor result-data (tensor-shape tensor) dtype requires-grad?)))
      (when requires-grad?
        (set-backward-fn! result
          (lambda ()
            ;; Gradient: sigm(x) * (1 - sigm(x)) * grad_out
            (let ((grad-out (tensor-grad result))
                  (grad-in (with-dtype dtype (vec n 0.0))))
              
              (with-dtype dtype
                 (do ((i 0 (+ i 1)))
                     ((= i n))
                   (let ((sig-val (elt-ref result-data i)))
                     (elt-set! grad-in i
                               (* (elt-ref grad-out i)
                                  sig-val
                                  (- 1.0 sig-val))))))
              
              (add-to-grad! tensor grad-in)))
          (list tensor)))
      result)))


  ;; Sigmoid implementation for better numerical stability, especially
  ;; with large negative values:

  (define (sigmoid-stable tensor)
    "Numerically stable sigmoid implementation.
     Uses different formulas for positive and negative x to avoid overflow."
  
  (let* ((dtype (tensor-dtype tensor))
         (data (tensor-data tensor))
         (n (vector-length-for-dtype data dtype))
         (result-data (with-dtype dtype (vec n 0.0)))         
         (requires-grad? (tensor-requires-grad? tensor)))
    
    ;; Forward: numerically stable sigmoid
    (with-dtype
     dtype
     (do ((i 0 (+ i 1)))
         ((= i n))
       (let ((x (elt-ref data i)))
         (elt-set! result-data i
                   (if (>= x 0.0)
                       ;; For x >= 0: sigm(x) = 1 / (1 + e^-x)
                       (/ 1.0 (+ 1.0 (exp (- x))))
                       ;; For x < 0: sigm(x) = e^x / (1 + e^x)
                       (let ((exp-x (exp x)))
                         (/ exp-x (+ 1.0 exp-x))))))))
    
    (let ((result (make-base-tensor result-data (tensor-shape tensor) dtype requires-grad?)))
      (when requires-grad?
        (set-backward-fn! result
          (lambda ()
            (let ((grad-out (tensor-grad result))
                  (grad-in (with-dtype dtype (vec n 0.0))))
              
              (with-dtype dtype
                 (do ((i 0 (+ i 1)))
                     ((= i n))
                   (let ((sig-val (elt-ref result-data i)))
                     (elt-set! grad-in i
                                    (* (elt-ref grad-out i)
                                       sig-val
                                       (- 1.0 sig-val))))))
              
              (add-to-grad! tensor grad-in)))
          (list tensor)))
      result)))

  
  ;; Softplus: log(1 + e^x) - smooth approximation of ReLU
  (define (softplus tensor #!key (beta 1.0))
    "Softplus activation: log(1 + e^(beta*x)) / beta
   Gradient: sigmoid(beta*x)"
  
  (let* ((dtype (tensor-dtype tensor))
         (data (tensor-data tensor))
         (n (vector-length-for-dtype data dtype))
         (result-data (with-dtype dtype (vec n 0.0)))         
         (requires-grad? (tensor-requires-grad? tensor)))
    
    (with-dtype dtype
                (do ((i 0 (+ i 1)))
                    ((= i n))
                  (let ((x (* beta (elt-ref data i))))
                    (elt-set! result-data i
                              (/ (log (+ 1.0 (exp x))) beta)))))
    
    (let ((result (make-base-tensor result-data (tensor-shape tensor) dtype requires-grad?)))
      (when requires-grad?
        (set-backward-fn! result
          (lambda ()
            (let ((grad-out (tensor-grad result))
                  (grad-in (with-dtype dtype (vec n 0.0))))
              
              ;; Gradient is sigmoid(beta*x)
              (with-dtype dtype
                          (do ((i 0 (+ i 1)))
                              ((= i n))
                            (let* ((x (* beta (elt-ref data i)))
                                   (sig (/ 1.0 (+ 1.0 (exp (- x))))))
                              (elt-set! grad-in i
                                        (* (elt-ref grad-out i) sig)))))
              
              (add-to-grad! tensor grad-in)))
          (list tensor)))
      result)))

  ;; Leaky ReLU: max(alpha*x, x)
  (define (leaky-relu tensor #!key (alpha 0.01))
  "Leaky ReLU activation: max(alpha*x, x)
   Gradient: 1 if x > 0, else alpha"
  
  (let* ((dtype (tensor-dtype tensor))
         (data (tensor-data tensor))
         (n (vector-length-for-dtype data dtype))
         (result-data (with-dtype dtype (vec n 0.0)))
         (requires-grad? (tensor-requires-grad? tensor)))
    
    (with-dtype dtype
                (do ((i 0 (+ i 1)))
                    ((= i n))
                  (let ((x (elt-ref data i)))
                    (elt-set! result-data i
                              (if (> x 0.0) x (* alpha x))))))
    
    (let ((result (make-base-tensor result-data (tensor-shape tensor) dtype requires-grad?)))
      (when requires-grad?
        (set-backward-fn! result
          (lambda ()
            (let ((grad-out (tensor-grad result))
                  (grad-in (with-dtype dtype (vec n 0.0))))
              
              (with-dtype dtype
                          (do ((i 0 (+ i 1)))
                              ((= i n))
                            (elt-set! grad-in i
                                            (if (> (elt-ref data i) 0.0)
                                                (elt-ref grad-out i)
                                                (* alpha (elt-ref grad-out i))))))
              (add-to-grad! tensor grad-in)))
          (list tensor)))
      result)))


  ;; GeLU (Gaussian Error Linear Unit): x * \Phi(x)
  ;; Using tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x³)))
  (define (strict-gelu tensor)
    "GeLU activation: x * \\Phi(x) where Phi is the standard normal CDF.
     Uses tanh approximation for efficiency.
     Gradient: \\Phi(x) + x * \\phi(x) where \\phi is the standard normal PDF"
  
  (let* ((dtype (tensor-dtype tensor))
         (data (tensor-data tensor))
         (n (vector-length-for-dtype data dtype))
         (result-data (with-dtype dtype (vec n 0.0)))
         (requires-grad? (tensor-requires-grad? tensor))
         ;; Constants for GeLU approximation
         (sqrt-2-over-pi 0.7978845608028654)  ; sqrt(2/pi)
         (coeff 0.044715))
    
    ;; Forward: GeLU approximation
    (with-dtype dtype
       (do ((i 0 (+ i 1)))
           ((= i n))
         (let* ((x (elt-ref data i))
                (x3 (* x x x))
                (inner (* sqrt-2-over-pi (+ x (* coeff x3))))
                (tanh-val (fptanh inner)))
           (elt-set! result-data i
                     (* 0.5 x (+ 1.0 tanh-val))))))
    
    (let ((result (make-base-tensor result-data (tensor-shape tensor) dtype requires-grad?)))
      (when requires-grad?
        (set-backward-fn! result
          (lambda ()
            (let ((grad-out (tensor-grad result))
                  (grad-in (with-dtype dtype (vec n 0.0))))
              
              ;; Gradient computation using the approximation derivative
              (with-dtype dtype
                 (do ((i 0 (+ i 1)))
                     ((= i n))
                   (let* ((x (elt-ref data i))
                          (x2 (* x x))
                          (x3 (* x x2))
                          (inner (* sqrt-2-over-pi (+ x (* coeff x3))))
                          (tanh-val (fptanh inner))
                          (sech2 (- 1.0 (* tanh-val tanh-val)))
                          (d-inner (* sqrt-2-over-pi (+ 1.0 (* 3.0 coeff x2))))
                          (grad (* 0.5 (+ (+ 1.0 tanh-val)
                                         (* x sech2 d-inner)))))
                     (elt-set! grad-in i
                               (* (elt-ref grad-out i) grad)))))
              
              (add-to-grad! tensor grad-in)))
          (list tensor)))
      result)))

  ;; SiLU / Swish: x * sigmoid(x)
  (define (strict-silu tensor)
  "SiLU (Sigmoid Linear Unit) activation, also known as Swish: x * sigmoid(x)
   Gradient: sigmoid(x) * (1 + x * (1 - sigmoid(x)))"
  
  (let* ((dtype (tensor-dtype tensor))
         (data (tensor-data tensor))
         (n (vector-length-for-dtype data dtype))
         (result-data (with-dtype dtype (vec n 0.0)))         
         (requires-grad? (tensor-requires-grad? tensor)))
    
    ;; Forward: x * sigmoid(x)
    (with-dtype dtype
                (do ((i 0 (+ i 1)))
                    ((= i n))
                  (let* ((x (elt-ref data i))
                         (sig (/ 1.0 (+ 1.0 (exp (- x))))))
                    (elt-set! result-data i (* x sig)))))
    
    (let ((result (make-base-tensor result-data (tensor-shape tensor) dtype requires-grad?)))
      (when requires-grad?
        (set-backward-fn! result
          (lambda ()
            (let ((grad-out (tensor-grad result))
                  (grad-in (with-dtype dtype (vec n 0.0))))
              
              ;; Gradient: sigmoid(x) * (1 + x - x * sigmoid(x))
              (with-dtype dtype
                 (do ((i 0 (+ i 1)))
                     ((= i n))
                   (let* ((x (elt-ref data i))
                          (sig (/ 1.0 (+ 1.0 (exp (- x)))))
                          (grad (* sig (+ 1.0 (* x (- 1.0 sig))))))
                     (elt-set! grad-in i
                               (* (elt-ref grad-out i) grad)))))
              
              (add-to-grad! tensor grad-in)))
          (list tensor)))
      result)))


  (define (strict-softmax x #!key (axis -1))
    "Softmax activation with batch support.

     For 1D input (n_classes,): Standard softmax
     For 2D input (batch_size, n_classes): Softmax along axis (default: last axis)
   
     Args:
       x: Input tensor
       axis: Axis to apply softmax over (default: -1 for last axis)
   
     Returns:
       Tensor with same shape as input, where elements along axis sum to 1"
  
    (let* ((dtype (tensor-dtype x))
           (shape-x (tensor-shape x))
           (ndim (length shape-x))
           (data-x (tensor-data x))
           (requires-grad? (tensor-requires-grad? x)))
      
      ;; Normalize axis
      (let ((axis-norm (if (< axis 0) (+ ndim axis) axis)))
        
        (unless (and (>= axis-norm 0) (< axis-norm ndim))
          (error 'softmax (format #f "Axis ~A out of range for ~AD tensor" axis ndim)))
        
        (cond
         ;; Case 1: 1D input
         ((= ndim 1)
          (let* ((n (car shape-x))
                 (result-data (with-dtype dtype (vec n 0.0))))
            
            ;; Find max
            (let ((max-val (with-dtype dtype (fold max -inf.0 data-x))))
            
              ;; Compute exp(x - max) and sum with compensated summation
              (let ((exp-sum
                     (with-dtype dtype
                                 (let loop ((i 0) (sum 0.0) (c 0.0))
                                   (if (= i n)
                                       sum
                                       (let* ((exp-val (exp (- (elt-ref data-x i) max-val)))
                                              ;; Store exp value for later
                                              (_ (elt-set! result-data i exp-val))
                                              ;; compensated summation
                                              (y (- exp-val c))
                                              (t (+ sum y))
                                              (new-c (- (- t sum) y)))
                                         (loop (+ i 1) t new-c)))))))
              
                ;; Normalize using BLAS scal
                (with-dtype dtype (scal! n (/ 1.0 exp-sum) result-data))
              
                (let ((result (make-base-tensor result-data shape-x dtype requires-grad?)))
                
                  (when requires-grad?
                    (set-backward-fn!
                     result
                     (lambda ()
                       (let ((grad-out (tensor-grad result)))
                         
                         ;; Use BLAS dot for efficiency
                         (let* ((dot-prod (with-dtype dtype (dot n grad-out result-data)))
                                (grad-x (with-dtype dtype (vec n 0.0))))
                           
                           ;; grad_x = softmax * (grad_out - dot_prod)
                           (with-dtype dtype
                                       (copy-to grad-x grad-out)
                                       (do ((i 0 (+ i 1)))
                                           ((= i n))
                                         (elt-set! grad-x i
                                                   (* (elt-ref result-data i)
                                                      (- (elt-ref grad-x i) dot-prod)))))
                           
                           (add-to-grad! x grad-x))))
                     (list x)))
                  
                  result)))))
       
         ;; Case 2: 2D input, softmax over last axis (axis=1)
         ((and (= ndim 2) (= axis-norm 1))
          (let ((batch-size (car shape-x))
                (n-classes (cadr shape-x)))
            
            (let ((result-data (with-dtype dtype (vec (* batch-size n-classes) 0.0))))
              
              ;; Process each batch element
              (with-dtype dtype
                          (do ((b 0 (+ b 1)))
                              ((= b batch-size))
                            
                            (let ((offset (* b n-classes)))
                              
                              ;; Extract row
                              (let ((row (vec n-classes 0.0)))
                                (copy-to row data-x Xoffset: offset size: n-classes)
                                
                                ;; Find max for this row
                                (let ((max-val (fold max -inf.0 row)))
                                  
                                  ;; Compute exp(x - max) and sum
                                  (let ((exp-sum
                                         (let loop ((i 0) (sum 0.0) (c 0.0))
                                           (if (= i n-classes)
                                               sum
                                               (let* ((exp-val (exp (- (elt-ref row i) max-val)))
                                                      (_ (elt-set! row i exp-val))
                                                      (y (- exp-val c))
                                                      (t (+ sum y))
                                                      (new-c (- (- t sum) y)))
                                                 (loop (+ i 1) t new-c))))))
                                    
                                    ;; Normalize
                                    (scal! n-classes (/ 1.0 exp-sum) row)
                                    
                                    ;; Copy back to result
                                    (copy-to result-data row Yoffset: offset size: n-classes)))))))
              
              (let ((result (make-base-tensor result-data shape-x dtype requires-grad?)))
                
                (when requires-grad?
                  (set-backward-fn!
                   result
                   (lambda ()
                     (let ((grad-out (tensor-grad result))
                           (grad-x (with-dtype dtype (vec (* batch-size n-classes) 0.0))))
                       
                       ;; Process each batch element
                       (with-dtype dtype
                                   (do ((b 0 (+ b 1)))
                                       ((= b batch-size))
                                     
                                     (let ((offset (* b n-classes)))
                                       
                                       ;; Extract rows
                                       (let ((grad-row (vec n-classes 0.0))
                                             (softmax-row (vec n-classes 0.0)))
                                         
                                         (copy-to grad-row grad-out Xoffset: offset size: n-classes)
                                         (copy-to softmax-row result-data Xoffset: offset size: n-classes)
                                         
                                         ;; Compute dot product
                                         (let ((dot-prod (dot n-classes grad-row softmax-row)))
                                           
                                           ;; grad_x[b] = softmax[b] * (grad_out[b] - dot_prod)
                                           (do ((i 0 (+ i 1)))
                                               ((= i n-classes))
                                             (elt-set! grad-x (+ offset i)
                                                       (* (elt-ref softmax-row i)
                                                          (- (elt-ref grad-row i) dot-prod)))))))))
                       
                       (add-to-grad! x grad-x)))
                   (list x)))
                
                result))))
       
         ;; Case 3: 2D input, softmax over first axis (axis=0)
         ((and (= ndim 2) (= axis-norm 0))
          (let ((n-rows (car shape-x))
                (n-cols (cadr shape-x)))
            
            (let ((result-data (with-dtype dtype (vec (* n-rows n-cols) 0.0))))
              
              ;; Process each column
              (with-dtype dtype
                          (do ((col 0 (+ col 1)))
                              ((= col n-cols))
                            
                            ;; Extract column
                            (let ((column (vec n-rows 0.0)))
                              (do ((row 0 (+ row 1)))
                                  ((= row n-rows))
                                (elt-set! column row 
                                          (elt-ref data-x (+ (* row n-cols) col))))
                              
                              ;; Find max
                              (let ((max-val (fold max -inf.0 column)))
                                
                                ;; Compute softmax for column
                                (let ((exp-sum
                                       (let loop ((i 0) (sum 0.0) (c 0.0))
                                         (if (= i n-rows)
                                             sum
                                             (let* ((exp-val (exp (- (elt-ref column i) max-val)))
                                                    (_ (elt-set! column i exp-val))
                                                    (y (- exp-val c))
                                                    (t (+ sum y))
                                                    (new-c (- (- t sum) y)))
                                               (loop (+ i 1) t new-c))))))
                                  
                                  ;; Normalize and scatter back
                                  (scal! n-rows (/ 1.0 exp-sum) column)
                                  (do ((row 0 (+ row 1)))
                                      ((= row n-rows))
                                    (elt-set! result-data (+ (* row n-cols) col)
                                              (elt-ref column row))))))))
              
              (let ((result (make-base-tensor result-data shape-x dtype requires-grad?)))
                
                (when requires-grad?
                  (set-backward-fn!
                   result
                   (lambda ()
                     (let ((grad-out (tensor-grad result))
                           (grad-x (with-dtype dtype (vec (* n-rows n-cols) 0.0))))
                       
                       ;; Process each column
                       (with-dtype dtype
                                   (do ((col 0 (+ col 1)))
                                       ((= col n-cols))
                                     
                                     ;; Extract columns
                                     (let ((grad-col (vec n-rows 0.0))
                                           (softmax-col (vec n-rows 0.0)))
                                       
                                       (do ((row 0 (+ row 1)))
                                           ((= row n-rows))
                                         (elt-set! grad-col row
                                       (elt-ref grad-out (+ (* row n-cols) col)))
                                         (elt-set! softmax-col row
                                                   (elt-ref result-data (+ (* row n-cols) col))))
                                       
                                       ;; Compute dot product
                                       (let ((dot-prod (dot n-rows grad-col softmax-col)))
                                         
                                         ;; Scatter gradient back
                                         (do ((row 0 (+ row 1)))
                                             ((= row n-rows))
                                           (elt-set! grad-x (+ (* row n-cols) col)
                                                     (* (elt-ref softmax-col row)
                                                        (- (elt-ref grad-col row) dot-prod))))))))
                       
                       (add-to-grad! x grad-x)))
                   (list x)))
                
                result))))
         
         (else
          (error 'softmax 
                 (format #f "Softmax with axis=~A not yet implemented for ~AD tensors" 
                         axis ndim)))))))


  (define (strict-log-softmax x #!key (axis -1))
    "Log-softmax with batch support: log(softmax(x))
   
     More numerically stable than computing log(softmax(x)) separately.

     Forward: log_softmax(x)[i] = x[i] - max(x) - log(sum(exp(x[j] - max(x))))
   
     Gradient: dL/dx = dL/dy - exp(log_softmax) * sum(dL/dy)
   
     For 1D input (n_classes,): Standard log-softmax
     For 2D input (batch_size, n_classes): Log-softmax along axis
   
     Args:
       x: Input tensor
       axis: Axis to apply log-softmax over (default: -1 for last axis)"
  
    (let* ((dtype (tensor-dtype x))
           (shape-x (tensor-shape x))
           (ndim (length shape-x))
           (data-x (tensor-data x))
           (requires-grad? (tensor-requires-grad? x)))
      
      ;; Normalize axis
      (let ((axis-norm (if (< axis 0) (+ ndim axis) axis)))
        
        (unless (and (>= axis-norm 0) (< axis-norm ndim))
          (error 'log-softmax (format #f "Axis ~A out of range for ~AD tensor" axis ndim)))
        
        (cond
         ;; Case 1: 1D input
         ((= ndim 1)
          (let* ((n (car shape-x))
                 (result-data (with-dtype dtype (vec n 0.0))))
            
            ;; Find max
            (let ((max-val (with-dtype dtype (fold max -inf.0 data-x))))
              
              ;; Compute sum of exp(x - max)
              (let ((exp-sum
                     (with-dtype dtype
                                 (let loop ((i 0) (sum 0.0) (c 0.0))
                                   (if (= i n)
                                       sum
                                       (let* ((exp-val (exp (- (elt-ref data-x i) max-val)))
                                              (_ (elt-set! result-data i exp-val))
                                              (y (- exp-val c))
                                              (t (+ sum y))
                                              (new-c (- (- t sum) y)))
                                         (loop (+ i 1) t new-c)))))))
                
                (let ((log-sum-exp (log exp-sum)))
                  
                  ;; Compute: log_softmax[i] = x[i] - max - log_sum_exp
                  (with-dtype dtype
                              (do ((i 0 (+ i 1)))
                                  ((= i n))
                                (elt-set! result-data i
                                          (- (elt-ref data-x i) max-val log-sum-exp))))
                  
                  (let ((result (make-base-tensor result-data shape-x dtype requires-grad?)))
                    
                    (when requires-grad?
                      (set-backward-fn!
                       result
                       (lambda ()
                         (let ((grad-out (tensor-grad result)))
                           
                           ;; Compute sum of grad_out
                           (let ((grad-sum
                                  (with-dtype dtype
                                              (let loop ((i 0) (sum 0.0))
                                                (if (= i n)
                                                    sum
                                                    (loop (+ i 1) (+ sum (elt-ref grad-out i))))))))
                             
                             (let ((grad-x (with-dtype dtype (vec n 0.0))))
                               
                               ;; grad_x[i] = grad_out[i] - exp(log_softmax[i]) * grad_sum
                               (with-dtype dtype
                                           (do ((i 0 (+ i 1)))
                                               ((= i n))
                                             (elt-set! grad-x i
                                                       (- (elt-ref grad-out i)
                                                          (* (exp (elt-ref result-data i))
                                                             grad-sum)))))
                               
                               (add-to-grad! x grad-x)))))
                       (list x)))
                    
                    result))))))
         
         ;; Case 2: 2D input, log-softmax over last axis
         ((and (= ndim 2) (= axis-norm 1))
          (let ((batch-size (car shape-x))
                (n-classes (cadr shape-x)))
            
            (let ((result-data (with-dtype dtype (vec (* batch-size n-classes) 0.0))))
              
              ;; Process each batch element
              (with-dtype dtype
                          (do ((b 0 (+ b 1)))
                              ((= b batch-size))
                            
                            (let ((offset (* b n-classes)))
                              
                              ;; Extract row
                              (let ((row (vec n-classes 0.0)))
                                (copy-to row data-x Xoffset: offset size: n-classes)
                                
                                ;; Find max
                                (let ((max-val (fold max -inf.0 row)))
                                  
                                  ;; Compute sum of exp(x - max)
                                  (let ((exp-sum
                                         (let loop ((i 0) (sum 0.0) (c 0.0))
                                           (if (= i n-classes)
                                               sum
                                               (let* ((exp-val (exp (- (elt-ref row i) max-val)))
                                                      (y (- exp-val c))
                                                      (t (+ sum y))
                                                      (new-c (- (- t sum) y)))
                                                 (loop (+ i 1) t new-c))))))
                                    
                                    (let ((log-sum-exp (log exp-sum)))
                                      
                                      ;; Compute log-softmax for this row
                                      (do ((i 0 (+ i 1)))
                                          ((= i n-classes))
                                        (elt-set! result-data (+ offset i)
                                                  (- (elt-ref row i) max-val log-sum-exp))))))))))
            
            (let ((result (make-base-tensor result-data shape-x dtype requires-grad?)))
              
              (when requires-grad?
                (set-backward-fn!
                 result
                 (lambda ()
                   (let ((grad-out (tensor-grad result))
                         (grad-x (with-dtype dtype (vec (* batch-size n-classes) 0.0))))
                     
                     ;; Process each batch element
                     (with-dtype dtype
                                 (do ((b 0 (+ b 1)))
                                     ((= b batch-size))
                                   
                                   (let ((offset (* b n-classes)))
                                     
                                     ;; Extract gradient row
                                     (let ((grad-row (vec n-classes 0.0)))
                                       (copy-to grad-row grad-out Xoffset: offset size: n-classes)
                                       
                                       ;; Sum gradients
                                       (let ((grad-sum
                                              (let loop ((i 0) (sum 0.0))
                                                (if (= i n-classes)
                                                    sum
                                                    (loop (+ i 1) (+ sum (elt-ref grad-row i)))))))
                                         
                                         ;; Compute gradient
                                         (do ((i 0 (+ i 1)))
                                             ((= i n-classes))
                                           (elt-set! grad-x (+ offset i)
                                                     (- (elt-ref grad-row i)
                                                        (* (exp (elt-ref result-data (+ offset i)))
                                                           grad-sum)))))))))
                     
                     (add-to-grad! x grad-x)))
                 (list x)))
              
              result))))
        
        (else
         (error 'log-softmax 
                (format #f "Log-softmax with axis=~A not yet implemented for ~AD tensors" 
                        axis ndim))))))
    )
  
  ;;; ==================================================================
  ;;; Loss Functions
  ;;; ==================================================================

  ;; Mean Squared Error Loss with batch support
  (define (scale-by-upstream! v loss-tensor dtype)
    "Multiply the local gradient V of a scalar loss by the loss's own
     gradient, so that losses compose (e.g. scaled or summed losses)."
    (let ((up (with-dtype dtype (elt-ref (tensor-grad loss-tensor) 0))))
      (unless (= up 1.0)
        (with-dtype dtype (scal! (vector-length-for-dtype v dtype) up v)))
      v))

  (define (mse-loss pred target #!key (reduction 'mean))
    "Mean Squared Error loss with batch support.
   
     Args:
       pred: Predictions tensor (any shape)
       target: Target tensor (same shape as pred)
       reduction: 'mean (default) - average over all elements
                  'sum' - sum over all elements
                  'none' - return per-element loss
   
     For batched inputs (batch_size, ...):
       - Computes loss per sample
       - Returns scalar (averaged or summed over batch)
   
     Gradient: Distributed across batch"
  
    (assert (eq? (tensor-dtype pred) (tensor-dtype target)))
    (assert (equal? (tensor-shape pred) (tensor-shape target)))
  
    (let* ((dtype (tensor-dtype pred))
           (data-pred (tensor-data pred))
           (data-target (tensor-data target))
           (n (vector-length-for-dtype data-pred dtype))
           (requires-grad? (tensor-requires-grad? pred)))
      
      (case reduction
        ;; Mean reduction: average over all elements
        ((mean)
         (let ((loss-value
                (with-dtype dtype
                            (let loop ((i 0) (sum 0.0))
                              (if (= i n)
                                  (* 0.5 (/ sum (exact->inexact n)))
                                  (let ((diff (- (elt-ref data-pred i)
                                                 (elt-ref data-target i))))
                                    (loop (+ i 1) (+ sum (* diff diff)))))))))
         
           (let ((loss-tensor (make-base-tensor
                               (with-dtype dtype (vec0 loss-value))
                               '(1) dtype requires-grad?)))
             (when requires-grad?
               (set-backward-fn!
                loss-tensor
                (lambda ()
                  ;; Gradient: dL/d pred_i = (1/n) * (pred_i - target_i)
                  (let ((grad-pred (with-dtype dtype (vec n 0.0)))
                        (scale-factor (/ 1.0 (exact->inexact n))))
                    (with-dtype dtype
                                (do ((i 0 (+ i 1)))
                                    ((= i n))
                                  (elt-set! grad-pred i
                                            (* scale-factor
                                               (- (elt-ref data-pred i)
                                                  (elt-ref data-target i))))))
                   
                    (add-to-grad! pred (scale-by-upstream! grad-pred loss-tensor dtype))))
                (list pred)))
             loss-tensor)))
      
        ;; Sum reduction: sum over all elements
        ((sum)
         (let ((loss-value
                (with-dtype dtype
                            (let loop ((i 0) (sum 0.0))
                              (if (= i n)
                                  (* 0.5 sum)
                                  (let ((diff (- (elt-ref data-pred i)
                                                 (elt-ref data-target i))))
                                    (loop (+ i 1) (+ sum (* diff diff)))))))))
           
           (let ((loss-tensor (make-base-tensor
                               (with-dtype dtype (vec0 loss-value))
                               '(1) dtype requires-grad?)))
             (when requires-grad?
               (set-backward-fn!
                loss-tensor
                (lambda ()
                  (let ((grad-pred (with-dtype dtype (vec n 0.0))))
                    (with-dtype dtype
                                (do ((i 0 (+ i 1)))
                                    ((= i n))
                                  (elt-set! grad-pred i
                                            (- (elt-ref data-pred i)
                                               (elt-ref data-target i)))))
                    
                    (add-to-grad! pred (scale-by-upstream! grad-pred loss-tensor dtype))))
                (list pred)))
             loss-tensor)))
        
        (else
         (error 'mse-loss 
                (format #f "Unknown reduction: ~A (expected 'mean or 'sum)" reduction))))))


  ;; Cross Entropy Loss with batch handling
  (define (cross-entropy-loss pred target #!key (reduction 'mean) (from-logits #f) (mask #f))
    "Cross Entropy loss with batch support.
   
     Args:
       pred: Predictions tensor
             If from-logits=#f: (batch_size, n_classes) with probabilities (softmax applied)
             If from-logits=#t: (batch_size, n_classes) with logits (raw scores)
       target: Target tensor
               One-hot: (batch_size, n_classes) with 0/1 values
               Class indices: (batch_size,) with integer class labels [0, n_classes)
       reduction: 'mean (default) - average over batch
                  'sum' - sum over batch
       from-logits: If true, apply log-softmax to pred first
       mask: Optional per-row weights for 2-D pred (tensor or f32/f64
             vector of batch_size non-negative numbers).  Weight 0 removes
             a row from the loss and from the gradient.  With 'mean the
             weighted sum is divided by the total weight; the loss is 0
             when the total weight is 0.

     Returns:
       Scalar loss tensor"

    (assert (eq? (tensor-dtype pred) (tensor-dtype target)))

    (let* ((dtype (tensor-dtype pred))
           (pred-shape (tensor-shape pred))
           (target-shape (tensor-shape target))
           (requires-grad? (tensor-requires-grad? pred)))

      (cond
       ((and mask (not (= (length pred-shape) 2)))
        (error 'cross-entropy-loss "mask requires 2-D predictions" pred-shape))

       ;; Case 0: 1D input (single sample)
       ((= (length pred-shape) 1)
        (let ((n-classes (car pred-shape)))
    
          ;; Apply log to get log-probabilities
          (let ((log-probs (if from-logits
                               (log-softmax pred)
                               ;; Already probabilities, take log
                               (let* ((data-pred (tensor-data pred))
                                      (log-data (with-dtype dtype (vec n-classes 0.0))))
                                 (with-dtype dtype
                                             (do ((i 0 (+ i 1)))
                                                 ((= i n-classes))
                                               (elt-set! log-data i
                                                         (log (max 1e-10 (elt-ref data-pred i))))))
                                 (make-base-tensor log-data pred-shape dtype #t)))))
      
            (let ((log-probs-data (tensor-data log-probs)))
        
              (cond
               
               ;; Target is one-hot encoded (n_classes,)
               ((equal? target-shape pred-shape)
                (let ((data-target (tensor-data target)))
                  
                  (let ((loss-value
                         (with-dtype dtype
                                     (let loop ((i 0) (sum 0.0))
                                       (if (= i n-classes)
                                           (- sum)
                                           (loop (+ i 1)
                                                 (+ sum (* (elt-ref data-target i)
                                                           (elt-ref log-probs-data i)))))))))
              
                    (let ((loss-tensor (make-base-tensor
                                        (with-dtype dtype (vec0 loss-value))
                                        '(1) dtype requires-grad?)))
                      (when requires-grad?
                        (set-backward-fn!
                         loss-tensor
                         (lambda ()
                           (if from-logits
                               (let ((grad-log-probs (with-dtype dtype (vec n-classes 0.0))))
                                 (with-dtype dtype
                                             (do ((i 0 (+ i 1)))
                                                 ((= i n-classes))
                                               (elt-set! grad-log-probs i
                                                         (- (elt-ref data-target i)))))
                                 (add-to-grad! log-probs (scale-by-upstream! grad-log-probs loss-tensor dtype)))
                               (let ((grad-pred (with-dtype dtype (vec n-classes 0.0)))
                                     (data-pred (tensor-data pred)))
                                 (with-dtype dtype
                                             (do ((i 0 (+ i 1)))
                                                 ((= i n-classes))
                                               (elt-set! grad-pred i
                                                         (- (/ (elt-ref data-target i)
                                                               (max 1e-10 (elt-ref data-pred i)))))))
                                 (add-to-grad! pred (scale-by-upstream! grad-pred loss-tensor dtype)))))
                         ;; With logits the gradient goes through log-softmax.
                         (if from-logits (list log-probs) (list pred))))
                      loss-tensor))))
         
               ;; Target is class index (scalar)
               ((equal? target-shape '(1))
                (let ((data-target (tensor-data target)))
            
                  (let ((loss-value
                         (with-dtype dtype
                                     (let* ((class-idx (inexact->exact (elt-ref data-target 0)))
                                            (log-prob (elt-ref log-probs-data class-idx)))
                                       (- log-prob)))))
              
                    (let ((loss-tensor (make-base-tensor
                                        (with-dtype dtype (vec0 loss-value))
                                        '(1) dtype requires-grad?)))
                      (when requires-grad?
                        (set-backward-fn!
                         loss-tensor
                         (lambda ()
                           (if from-logits
                               (let ((grad-log-probs (with-dtype dtype (vec n-classes 0.0)))
                                     (class-idx (inexact->exact (with-dtype dtype (elt-ref data-target 0)))))
                                 (with-dtype dtype
                                             (elt-set! grad-log-probs class-idx -1.0))
                                 (add-to-grad! log-probs (scale-by-upstream! grad-log-probs loss-tensor dtype)))
                               (let ((grad-pred (with-dtype dtype (vec n-classes 0.0)))
                                     (data-pred (tensor-data pred))
                                     (class-idx (inexact->exact (with-dtype dtype (elt-ref data-target 0)))))
                                 (with-dtype dtype
                                             (elt-set! grad-pred class-idx
                                                       (- (/ 1.0 (max 1e-10 (elt-ref data-pred class-idx))))))
                                 (add-to-grad! pred (scale-by-upstream! grad-pred loss-tensor dtype)))))
                         ;; With logits the gradient goes through log-softmax.
                         (if from-logits (list log-probs) (list pred))))
                      loss-tensor))))
               
               (else
                (error 'cross-entropy-loss 
                       (format #f "Target shape ~A incompatible with pred shape ~A" 
                               target-shape pred-shape))))))))
 
       ((= (length pred-shape) 2)
        (let* ((batch-size (car pred-shape))
               (n-classes (cadr pred-shape))
               (weights (and mask (loss-weights mask batch-size 'cross-entropy-loss)))
               ;; Weight of row b; 1 for every row without a mask
               (row-weight (if weights
                               (lambda (b) (f64vector-ref weights b))
                               (lambda (b) 1.0)))
               ;; Factor turning the weighted row sum into the loss
               (scale (case reduction
                        ((mean) (let ((total (if weights
                                                 (f64vector-total weights)
                                                 (exact->inexact batch-size))))
                                  (if (> total 0.0) (/ 1.0 total) 0.0)))
                        ((sum) 1.0)
                        (else (error 'cross-entropy-loss "Unknown reduction" reduction)))))
        
          ;; Apply log-softmax if needed
          (let ((log-probs (if from-logits
                               (log-softmax pred axis: -1)
                               ;; Already probabilities, take log
                               (let* ((data-pred (tensor-data pred))
                                      (n (* batch-size n-classes))
                                      (log-data (with-dtype dtype (vec n 0.0))))
                                 (with-dtype dtype
                                             (do ((i 0 (+ i 1)))
                                                 ((= i n))
                                               (elt-set! log-data i
                                                         (log (max 1e-10 (elt-ref data-pred i))))))
                                 (make-base-tensor log-data pred-shape dtype #t)))))
            
            (let ((log-probs-data (tensor-data log-probs)))
              
              (cond
               ;; Case 1: Target is one-hot encoded (batch_size, n_classes)
               ((equal? target-shape pred-shape)
                (let ((data-target (tensor-data target))
                      (n (* batch-size n-classes)))
                  
                  (let ((loss-value
                         (with-dtype dtype
                                     (let loop ((i 0) (sum 0.0))
                                       (if (= i n)
                                           (- (* scale sum))
                                           (loop (+ i 1)
                                                 (+ sum (* (row-weight (quotient i n-classes))
                                                           (elt-ref data-target i)
                                                           (elt-ref log-probs-data i)))))))))
                    
                    (let ((loss-tensor (make-base-tensor
                                        (with-dtype dtype (vec0 loss-value))
                                        '(1) dtype requires-grad?)))
                      (when requires-grad?
                        (set-backward-fn!
                         loss-tensor
                         (lambda ()
                           ;; For one-hot targets: grad = -target / pred (if not from-logits)
                           ;; or use log-softmax gradient if from-logits
                           (if from-logits
                               ;; Gradient flows through log-softmax
                               (let ((grad-log-probs (with-dtype dtype (vec n 0.0))))
                                 (with-dtype dtype
                                             (do ((i 0 (+ i 1)))
                                                 ((= i n))
                                               (elt-set! grad-log-probs i
                                                         (* (- scale)
                                                            (row-weight (quotient i n-classes))
                                                            (elt-ref data-target i)))))
                                 (add-to-grad! log-probs (scale-by-upstream! grad-log-probs loss-tensor dtype)))
                               
                               ;; Direct gradient to pred
                               (let ((grad-pred (with-dtype dtype (vec n 0.0)))
                                     (data-pred (tensor-data pred)))
                                 (with-dtype dtype
                                             (do ((i 0 (+ i 1)))
                                                 ((= i n))
                                               (elt-set! grad-pred i
                                                         (* (- scale)
                                                            (row-weight (quotient i n-classes))
                                                            (/ (elt-ref data-target i)
                                                               (max 1e-10 (elt-ref data-pred i)))))))
                                 (add-to-grad! pred (scale-by-upstream! grad-pred loss-tensor dtype)))))
                         ;; With logits the gradient goes through log-softmax.
                         (if from-logits (list log-probs) (list pred))))
                      loss-tensor))))
               
               ;; Case 2: Target is class indices (batch_size,)
               ((and (= (length target-shape) 1)
                     (= (car target-shape) batch-size))
                
                (let ((data-target (tensor-data target)))
                  
                  (let ((loss-value
                         (with-dtype dtype
                                     (let loop ((b 0) (sum 0.0))
                                       (if (= b batch-size)
                                           (- (* scale sum))
                                           (let ((w (row-weight b)))
                                             (if (= w 0.0)
                                                 ;; A masked row may hold any target value
                                                 (loop (+ b 1) sum)
                                                 (let* ((class-idx (inexact->exact (elt-ref data-target b)))
                                                        (log-prob (elt-ref log-probs-data
                                                                           (+ (* b n-classes) class-idx))))
                                                   (loop (+ b 1) (+ sum (* w log-prob)))))))))))
                    
                    (let ((loss-tensor (make-base-tensor
                                        (with-dtype dtype (vec0 loss-value))
                                        '(1) dtype requires-grad?)))
                      (when requires-grad?
                        (set-backward-fn!
                         loss-tensor
                         (lambda ()
                           (if from-logits
                               ;; Gradient through log-softmax: softmax - one_hot
                               (let ((grad-log-probs (with-dtype dtype
                                                                 (vec (* batch-size n-classes) 0.0))))
                                 (with-dtype dtype
                                             (do ((b 0 (+ b 1)))
                                                 ((= b batch-size))
                                               (let ((w (row-weight b)))
                                                 (unless (= w 0.0)
                                                   (let ((class-idx (inexact->exact (elt-ref data-target b)))
                                                         (offset (* b n-classes)))
                                                     (elt-set! grad-log-probs (+ offset class-idx)
                                                               (* (- scale) w)))))))
                                 (add-to-grad! log-probs (scale-by-upstream! grad-log-probs loss-tensor dtype)))
                               ;; Direct gradient to probabilities
                               (let ((grad-pred (with-dtype dtype
                                                            (vec (* batch-size n-classes) 0.0)))
                                     (data-pred (tensor-data pred)))
                                 (with-dtype dtype
                                             (do ((b 0 (+ b 1)))
                                                 ((= b batch-size))
                                               (let ((w (row-weight b)))
                                                 (unless (= w 0.0)
                                                   (let ((class-idx (inexact->exact (elt-ref data-target b)))
                                                         (offset (* b n-classes)))
                                                     (elt-set! grad-pred (+ offset class-idx)
                                                               (* (- scale) w
                                                                  (/ 1.0 (max 1e-10
                                                                              (elt-ref data-pred
                                                                                       (+ offset class-idx)))))))))))
                                 (add-to-grad! pred (scale-by-upstream! grad-pred loss-tensor dtype)))))
                         ;; With logits the gradient goes through log-softmax.
                         (if from-logits (list log-probs) (list pred))))
                      loss-tensor))))
               
               (else
                (error 'cross-entropy-loss 
                       (format #f "Target shape ~A incompatible with pred shape ~A"
                               target-shape pred-shape)))))))))
      ))

  (define (loss-weights mask n who)
    "Convert MASK, a tensor or an f32/f64 vector of N non-negative
     weights, to an f64vector.  WHO names the caller in error messages."
    (let* ((v (if (tensor? mask) (tensor-data mask) mask))
           (len (cond ((f32vector? v) (f32vector-length v))
                      ((f64vector? v) (f64vector-length v))
                      (else (error who "mask must be a tensor or an f32/f64 vector"
                                   mask)))))
      (unless (= len n)
        (error who (format #f "mask has ~A elements, expected ~A" len n)))
      (let ((w (make-f64vector n 0.0)))
        (do ((i 0 (+ i 1))) ((= i n) w)
          (f64vector-set! w i (if (f32vector? v)
                                  (f32vector-ref v i)
                                  (f64vector-ref v i)))))))

  (define (f64vector-total v)
    "Sum of the elements of the f64vector V."
    (let ((n (f64vector-length v)))
      (let loop ((i 0) (s 0.0))
        (if (= i n) s (loop (+ i 1) (+ s (f64vector-ref v i)))))))

  (define (binary-cross-entropy-with-logits logits target
                                            #!key (reduction 'mean) (mask #f))
    "Binary cross-entropy on logits, element-wise over tensors of any shape.

     For a logit q and a target t in [0, 1] the loss is
       l = softplus(q) - t q = max(q, 0) - t q + log(1 + exp(-|q|)),
     which equals -[t log sigmoid(q) + (1 - t) log(1 - sigmoid(q))] and
     never overflows.  The gradient with respect to q is sigmoid(q) - t.
     The target is treated as a constant.

     Args:
       logits: Tensor of logits
       target: Tensor of targets, same shape and dtype as logits
       reduction: 'mean (default) - weighted mean over all elements
                  'sum            - weighted sum over all elements
                  'none           - per-element weighted losses, shape of logits
       mask: Optional per-element weights (tensor or f32/f64 vector with as
             many elements as logits).  Weight 0 removes an element from the
             loss.  With 'mean the weighted sum is divided by the total
             weight; the loss is 0 when the total weight is 0.

     Returns:
       Loss tensor: shape (1) for 'mean and 'sum, shape of logits for 'none"

    (assert (eq? (tensor-dtype logits) (tensor-dtype target)))
    (unless (equal? (tensor-shape logits) (tensor-shape target))
      (error 'binary-cross-entropy-with-logits
             (format #f "Target shape ~A differs from logits shape ~A"
                     (tensor-shape target) (tensor-shape logits))))

    (let* ((dtype (tensor-dtype logits))
           (shape (tensor-shape logits))
           (q (tensor-data logits))
           (t (tensor-data target))
           (n (vector-length-for-dtype q dtype))
           (weights (and mask (loss-weights mask n 'binary-cross-entropy-with-logits)))
           (weight (if weights
                       (lambda (i) (f64vector-ref weights i))
                       (lambda (i) 1.0)))
           (scale (case reduction
                    ((mean) (let ((total (if weights
                                             (f64vector-total weights)
                                             (exact->inexact n))))
                              (if (> total 0.0) (/ 1.0 total) 0.0)))
                    ((sum none) 1.0)
                    (else (error 'binary-cross-entropy-with-logits
                                 "Unknown reduction" reduction))))
           (requires-grad? (tensor-requires-grad? logits))
           (losses (with-dtype dtype (vec n 0.0))))

      ;; Local gradient d(loss)/d(q_i), before the upstream gradient
      (define (local-gradient)
        (let ((g (with-dtype dtype (vec n 0.0))))
          (with-dtype dtype
            (do ((i 0 (+ i 1))) ((= i n))
              (let* ((qi (elt-ref q i))
                     (sig (if (>= qi 0.0)
                              (/ 1.0 (+ 1.0 (exp (- qi))))
                              (let ((e (exp qi))) (/ e (+ 1.0 e))))))
                (elt-set! g i (* scale (weight i) (- sig (elt-ref t i)))))))
          g))

      ;; Per-element weighted losses
      (with-dtype dtype
        (do ((i 0 (+ i 1))) ((= i n))
          (let ((qi (elt-ref q i)))
            (elt-set! losses i
                      (* (weight i)
                         (+ (max qi 0.0)
                            (- (* (elt-ref t i) qi))
                            (log1p (exp (- (abs qi))))))))))

      (if (eq? reduction 'none)
          (let ((result (make-base-tensor losses shape dtype requires-grad?)))
            (when requires-grad?
              (set-backward-fn!
               result
               (lambda ()
                 (let ((g (local-gradient))
                       (up (tensor-grad result)))
                   (with-dtype dtype
                     (do ((i 0 (+ i 1))) ((= i n))
                       (elt-set! g i (* (elt-ref g i) (elt-ref up i)))))
                   (add-to-grad! logits g)))
               (list logits)))
            result)
          (let* ((total (with-dtype dtype
                          (let loop ((i 0) (s 0.0))
                            (if (= i n) s (loop (+ i 1) (+ s (elt-ref losses i)))))))
                 (loss-tensor (make-base-tensor (with-dtype dtype (vec0 (* scale total)))
                                                '(1) dtype requires-grad?)))
            (when requires-grad?
              (set-backward-fn!
               loss-tensor
               (lambda ()
                 (add-to-grad! logits
                               (scale-by-upstream! (local-gradient) loss-tensor dtype)))
               (list logits)))
            loss-tensor))))

  ;; The stablemax transform of one logit, x + 1 for x >= 0 and
  ;; 1 / (1 - x) below, and its derivative divided by its value,
  ;; 1 / (1 + |x|).
  (define (stablemax-s x) (if (>= x 0.0) (+ x 1.0) (/ 1.0 (- 1.0 x))))
  (define (stablemax-ds/s x) (/ 1.0 (+ 1.0 (abs x))))

  (define (stablemax-cross-entropy-loss pred target #!key (reduction 'mean) (mask #f))
    "Cross-entropy of the rows of PRED (batch_size, n_classes), or of a
     single row (n_classes), under stablemax instead of softmax.

     Stablemax maps a logit x to s(x) = x + 1 for x >= 0 and 1 / (1 - x)
     for x < 0, and the probability of class j to s(x_j) / sum_k s(x_k).
     Unlike exp, s grows linearly, so the probabilities cannot saturate
     and the loss does not drive logits towards infinity.  The loss of a
     row with class c is -log s(x_c) + log sum_k s(x_k); with a one-hot
     or soft target t it is -sum_j t_j log p_j.  The gradient with
     respect to x_j is (m p_j - t_j) / (1 + |x_j|), m = sum_j t_j.  The
     loss is computed in double precision.

     TARGET is one-hot or soft, with the shape of PRED, or the class of
     each row: shape (batch_size), or (1) for a single row.  REDUCTION
     'mean (the default) averages over rows, 'sum adds them.  MASK, for
     2-D PRED, gives per-row weights as for cross-entropy-loss: weight 0
     removes a row, and with 'mean the weighted sum is divided by the
     total weight (0 when the total weight is 0).

     Returns a loss tensor of shape (1)."
    (assert (eq? (tensor-dtype pred) (tensor-dtype target)))
    (let* ((dtype (tensor-dtype pred))
           (pred-shape (tensor-shape pred))
           (single? (= (length pred-shape) 1))
           (rows (if single? 1 (car pred-shape)))
           (n-classes (if single? (car pred-shape) (cadr pred-shape)))
           (target-shape (tensor-shape target))
           (one-hot? (equal? target-shape pred-shape))
           (requires-grad? (tensor-requires-grad? pred)))
      (unless (<= 1 (length pred-shape) 2)
        (error 'stablemax-cross-entropy-loss "predictions must be 1-D or 2-D" pred-shape))
      (when (and mask single?)
        (error 'stablemax-cross-entropy-loss "mask requires 2-D predictions" pred-shape))
      (unless (or one-hot?
                  (equal? target-shape (if single? '(1) (list rows))))
        (error 'stablemax-cross-entropy-loss
               (format #f "Target shape ~A incompatible with pred shape ~A"
                       target-shape pred-shape)))
      (let* ((x (tensor-data pred))
             (t (tensor-data target))
             (n (* rows n-classes))
             (weights (and mask (loss-weights mask rows 'stablemax-cross-entropy-loss)))
             (row-weight (if weights (lambda (b) (f64vector-ref weights b)) (lambda (b) 1.0)))
             (scale (case reduction
                      ((mean) (let ((total (if weights
                                               (f64vector-total weights)
                                               (exact->inexact rows))))
                                (if (> total 0.0) (/ 1.0 total) 0.0)))
                      ((sum) 1.0)
                      (else (error 'stablemax-cross-entropy-loss
                                   "Unknown reduction" reduction))))
             (xref (lambda (i) (with-dtype dtype (elt-ref x i))))
             ;; Target weight of class j in row b
             (tref (if one-hot?
                       (lambda (b j) (with-dtype dtype (elt-ref t (+ (* b n-classes) j))))
                       (lambda (b j)
                         (if (= j (inexact->exact (with-dtype dtype (elt-ref t b)))) 1.0 0.0))))
             ;; Sum of s over each row that counts
             (totals (let ((v (make-f64vector rows 0.0)))
                       (do ((b 0 (+ b 1))) ((= b rows) v)
                         (unless (= (row-weight b) 0.0)
                           (do ((j 0 (+ j 1))
                                (s 0.0 (+ s (stablemax-s (xref (+ (* b n-classes) j))))))
                               ((= j n-classes) (f64vector-set! v b s)))))))
             ;; Loss of row b, without its weight
             (row-loss
              (lambda (b)
                (let ((log-total (log (f64vector-ref totals b))))
                  (do ((j 0 (+ j 1))
                       (l 0.0 (let ((tj (tref b j)))
                                (if (= tj 0.0)
                                    l
                                    (+ l (* tj (- log-total
                                                  (log (stablemax-s
                                                        (xref (+ (* b n-classes) j)))))))))))
                      ((= j n-classes) l)))))
             (loss-value
              (do ((b 0 (+ b 1))
                   (sum 0.0 (let ((w (row-weight b)))
                              ;; A masked row may hold any target value
                              (if (= w 0.0) sum (+ sum (* w (row-loss b)))))))
                  ((= b rows) (* scale sum))))
             (loss-tensor (make-base-tensor (with-dtype dtype (vec0 loss-value))
                                            '(1) dtype requires-grad?)))
        (when requires-grad?
          (set-backward-fn!
           loss-tensor
           (lambda ()
             (let ((g (with-dtype dtype (vec n 0.0))))
               (do ((b 0 (+ b 1))) ((= b rows))
                 (let ((w (row-weight b)))
                   (unless (= w 0.0)
                     (let ((total (f64vector-ref totals b))
                           (mass (do ((j 0 (+ j 1)) (s 0.0 (+ s (tref b j))))
                                     ((= j n-classes) s))))
                       (do ((j 0 (+ j 1))) ((= j n-classes))
                         (let* ((i (+ (* b n-classes) j))
                                (xi (xref i)))
                           (with-dtype dtype
                             (elt-set! g i (* scale w (stablemax-ds/s xi)
                                              (- (* mass (/ (stablemax-s xi) total))
                                                 (tref b j)))))))))))
               (add-to-grad! pred (scale-by-upstream! g loss-tensor dtype))))
           (list pred)))
        loss-tensor)))


  ;;; ==================================================================
  ;;; Reduction Operations (Gradient-Aware Fold)
  ;;; ==================================================================

  (define (reduce-tensor tensor reducer #!key (compute-gradient #f))
    "Generic reduction operation that maintains gradient flow.
   
     Args:
     tensor: Input tensor to reduce
     reducer: Function (element accumulator) -> new-accumulator
              Applied to each element in forward pass
     compute-gradient: Optional function (grad-out index value all-values) -> grad-in
                       Computes gradient for element at index
                       If not provided, assumes uniform distribution (like sum)
   
     Returns:
     Scalar tensor with reduced value
   
     Example:
     (reduce-tensor x +)                     ; Sum
     (reduce-tensor x *)                     ; Product  
     (reduce-tensor x + compute-gradient: ...) ; Custom gradient"
  
    (let* ((dtype (tensor-dtype tensor))
           (data (tensor-data tensor))
           (n (vector-length-for-dtype data dtype))
           (requires-grad? (tensor-requires-grad? tensor)))
      
      ;; Forward pass: apply reducer
      (let ((result-val 
             (with-dtype dtype
                         (let loop ((i 1) (acc (elt-ref data 0)))
                           (if (= i n) acc
                               (loop (+ i 1) 
                                     (reducer (elt-ref data i) acc)))))))
        
        (let* ((result-data (with-dtype dtype (vec0 result-val)))
               (result (make-base-tensor result-data '(1) dtype requires-grad?)))
          
          (when requires-grad?
            (set-backward-fn!
             result
             (lambda ()
               (let* ((grad-out (tensor-grad result))
                      (grad-scalar (with-dtype dtype (elt-ref grad-out 0)))
                      (grad-in (with-dtype dtype (vec n 0.0))))
                 
                 (if compute-gradient
                     ;; Custom gradient distribution
                     (let ((all-values (with-dtype
                                        dtype
                                        (let loop ((i 0) (acc '()))
                                          (if (= i n) (reverse acc)
                                              (loop (+ i 1) 
                                                    (cons (elt-ref data i) acc)))))))
                       (with-dtype dtype
                                   (do ((i 0 (+ i 1)))
                                       ((= i n))
                                     (let ((grad-contrib 
                                            (compute-gradient grad-scalar i 
                                                              (elt-ref data i) 
                                                              all-values)))
                                       (elt-set! grad-in i grad-contrib)))))
                     
                     ;; Default: uniform distribution (sum-like)
                     (with-dtype dtype
                                 (do ((i 0 (+ i 1)))
                                     ((= i n))
                                   (elt-set! grad-in i grad-scalar))))
                 
                 (add-to-grad! tensor grad-in)))
             (list tensor)))
          
          result))
      ))


;;; Specialized reductions with proper gradients

  (define (sum-tensor tensor)
    "Sum all elements in tensor (gradient: uniform distribution)"
    (reduce-tensor tensor +))

  (define (mean-tensor tensor)
    "Mean of all elements in tensor"
    (let* ((dtype (tensor-dtype tensor))
           (data (tensor-data tensor))
           (n (vector-length-for-dtype data dtype))
           (sum (reduce-tensor tensor +)))
      ;; mean = sum / n
      (scale-op sum (/ 1.0 (exact->inexact n)))))
  
  (define (product-tensor tensor)
    "Product of all elements (gradient uses product rule)"
    (reduce-tensor tensor *
                   compute-gradient:
                   (lambda (grad-scalar idx val all-values)
                     ;; d(prod)/dx_i = prod / x_i
                     ;; grad_i = grad_out * (prod / x_i)
                     (let ((prod (fold * 1.0 all-values)))
                       (if (> val 0.0) ;; Avoid division by zero
                           (* grad-scalar (/ prod val)) 
                           0.0))
                     ))
    )



  ;;; ==================================================================
  ;;; Utilities
  ;;; ==================================================================

  (define (strict-rmsnorm x weight #!key (epsilon 1e-5))
  "Root Mean Square Normalization with batch support.
   
   For 1D input (d_model,): Standard RMSNorm
   For 2D input (batch_size, d_model): RMSNorm applied to each batch element independently
   For input with more axes (..., d_model): RMSNorm of every vector along the last axis

   Formula per element: output[i] = (x[i] / RMS(x)) * weight[i]
   where RMS(x) = sqrt(mean(x^2) + epsilon)"
  
  (assert (eq? (tensor-dtype x) (tensor-dtype weight)))
  
  (let* ((dtype (tensor-dtype x))
         (x-shape (tensor-shape x))
         (ndim (length x-shape))
         (data-x (tensor-data x))
         (data-w (tensor-data weight))
         (requires-grad? (or (tensor-requires-grad? x)
                             (tensor-requires-grad? weight))))
    
    (cond
     ;; Case 1: 1D input (single vector)
     ((= ndim 1)
      (let ((d-model (car x-shape)))
        
        (unless (= d-model (car (tensor-shape weight)))
          (error 'rmsnorm "Weight dimension mismatch"))
        
        (let* ((n d-model)
               ;; Compute RMS using BLAS dot
               (x-dot-x (with-dtype dtype (dot n data-x data-x)))
               (rms (sqrt (+ epsilon (/ x-dot-x (exact->inexact n)))))
               (inv-rms (/ 1.0 rms))
               
               (result-data (with-dtype dtype (vec n 0.0)))
               (normalized-data (with-dtype dtype (vec n 0.0))))
          
          ;; Copy and scale: normalized = x / rms
          (with-dtype dtype
                      (copy-to normalized-data data-x)
                      (scal! n inv-rms normalized-data))
          
          ;; Element-wise multiply with weight
          (with-dtype dtype
                      (do ((i 0 (+ i 1)))
                          ((= i n))
                        (elt-set! result-data i
                                  (* (elt-ref normalized-data i)
                                     (elt-ref data-w i)))))
          
          (let ((result (make-base-tensor result-data x-shape dtype requires-grad?)))
            
            (when requires-grad?
              (set-backward-fn!
               result
               (lambda ()
                 (let ((grad-out (tensor-grad result)))
                   
                   ;; Gradient for weight
                   (when (tensor-requires-grad? weight)
                     (let ((grad-weight (with-dtype dtype (vec n 0.0))))
                       (with-dtype dtype
                                   (do ((i 0 (+ i 1)))
                                       ((= i n))
                                     (elt-set! grad-weight i
                                               (* (elt-ref grad-out i)
                                                  (elt-ref normalized-data i)))))
                       (add-to-grad! weight grad-weight)))
                    
                    ;; Gradient for x
                    (when (tensor-requires-grad? x)
                      (let ((grad-normalized (with-dtype dtype (vec n 0.0))))
                        
                        ;; grad_normalized = grad_out * weight
                        (with-dtype dtype
                                    (do ((i 0 (+ i 1)))
                                        ((= i n))
                                      (elt-set! grad-normalized i
                                                (* (elt-ref grad-out i)
                                                   (elt-ref data-w i)))))
                        
                        ;; dx = (gn - xhat * mean(gn . xhat)) / rms, xhat = x / rms
                        (let* ((dot-prod (with-dtype dtype (dot n grad-normalized normalized-data)))
                               (mean-term (/ dot-prod (exact->inexact n)))
                               (grad-x (with-dtype dtype (vec n 0.0))))
                          
                          ;; Compute: grad_x = (grad_normalized - normalized * mean_term) / rms
                          (with-dtype dtype
                                      (copy-to grad-x grad-normalized)
                                      ;; Subtract: grad_x -= normalized * mean_term
                                      (axpy! n (- mean-term) normalized-data grad-x)
                                      ;; Scale: grad_x /= rms
                                      (scal! n inv-rms grad-x))
                          
                          (add-to-grad! x grad-x))))))
               (list x weight)))
            
            result))))
     
     ;; Case 2: 2D input (batch of vectors)
     ((= ndim 2)
      (let ((batch-size (car x-shape))
            (d-model (cadr x-shape)))
        
        (unless (= d-model (car (tensor-shape weight)))
          (error 'rmsnorm "Weight dimension mismatch"))
        
        (let* ((result-data (with-dtype dtype (vec (* batch-size d-model) 0.0)))
               (normalized-data (with-dtype dtype (vec (* batch-size d-model) 0.0)))
               (rms-values (with-dtype dtype (vec batch-size 0.0))))
          
          ;; Process each batch element separately
          (with-dtype dtype
                      (do ((b 0 (+ b 1)))
                          ((= b batch-size))
                        
                        (let ((offset (* b d-model)))
                
                          ;; Compute RMS for this batch element using BLAS
                          (let* ((x-row (vec d-model 0.0)))
                            ;; Copy row using BLAS
                            (copy-to x-row data-x Xoffset: offset size: d-model)
                            
                            (let* ((x-dot-x (dot d-model x-row x-row))
                                   (rms (sqrt (+ epsilon (/ x-dot-x (exact->inexact d-model)))))
                                   (inv-rms (/ 1.0 rms)))
                    
                              ;; Store RMS for backward pass
                              (elt-set! rms-values b rms)
                    
                              ;; Normalize this row using BLAS scal!
                              (scal! d-model inv-rms x-row)
                    
                              ;; Store normalized values and apply weight
                              ;; Copy normalized values to normalized-data
                              (copy-to normalized-data x-row Yoffset: offset size: d-model)
                    
                              ;; Element-wise multiply with weight
                              (do ((i 0 (+ i 1)))
                                  ((= i d-model))
                                (elt-set! result-data (+ offset i)
                                          (* (elt-ref x-row i)
                                             (elt-ref data-w i)))))))))
          
          (let ((result (make-base-tensor result-data x-shape dtype requires-grad?)))
            
            (when requires-grad?
              (set-backward-fn! result
                (lambda ()
                  (let ((grad-out (tensor-grad result)))
                    
                    ;; Gradient for weight (sum across batch) using BLAS
                    (when (tensor-requires-grad? weight)
                      (let ((grad-weight (with-dtype dtype (vec d-model 0.0))))
                        (with-dtype dtype
                                    (do ((b 0 (+ b 1)))
                                        ((= b batch-size))
                                      (let ((offset (* b d-model)))
                                        ;; For each batch element, accumulate:
                                        ;; grad_weight += grad_out[b] * normalized[b]
                                        (do ((i 0 (+ i 1)))
                                            ((= i d-model))
                                          (elt-set! grad-weight i
                                                    (+ (elt-ref grad-weight i)
                                                       (* (elt-ref grad-out (+ offset i))
                                                          (elt-ref normalized-data (+ offset i)))))))))
                        (add-to-grad! weight grad-weight)))
                    
                    ;; Gradient for x (per batch element) using BLAS
                    (when (tensor-requires-grad? x)
                      (let ((grad-x (with-dtype dtype (vec (* batch-size d-model) 0.0))))
                        
                        (with-dtype dtype
                                    (do ((b 0 (+ b 1)))
                                        ((= b batch-size))
                                      
                                      (let ((offset (* b d-model))
                                            (inv-rms (/ 1.0 (elt-ref rms-values b))))
                                        
                                        ;; Extract rows for this batch element
                                        (let ((grad-normalized (vec d-model 0.0))
                                              (x-row (vec d-model 0.0))
                                              (normalized-row (vec d-model 0.0)))
                                          
                                          ;; Copy using BLAS
                                          (copy-to x-row data-x Xoffset: offset size: d-model)
                                          (copy-to normalized-row normalized-data 
                                                   Xoffset: offset size: d-model)
                                          
                                          ;; Compute grad_normalized = grad_out * weight element-wise
                                          (do ((i 0 (+ i 1)))
                                              ((= i d-model))
                                            (elt-set! grad-normalized i
                                                      (* (elt-ref grad-out (+ offset i))
                                                         (elt-ref data-w i))))
                                          
                                          ;; Compute dot product using BLAS
                                          ;; dx = (gn - xhat * mean(gn . xhat)) / rms, xhat = x / rms
                                          (let* ((dot-prod (dot d-model grad-normalized normalized-row))
                                                 (mean-term (/ dot-prod (exact->inexact d-model)))
                                                 (grad-row (vec d-model 0.0)))
                                            
                                            ;; grad_row = grad_normalized (copy)
                                            (copy-to grad-row grad-normalized)
                                            
                                            ;; grad_row -= normalized_row * mean_term (using BLAS axpy!)
                                            (axpy! d-model (- mean-term) normalized-row grad-row)
                                            
                                            ;; grad_row *= inv_rms (using BLAS scal!)
                                            (scal! d-model inv-rms grad-row)
                                            
                                            ;; Copy result to grad-x
                                            (copy-to grad-x grad-row Yoffset: offset size: d-model))))))
                        
                        (add-to-grad! x grad-x)))))
                (list x weight)))
            
            result))))
     
     ;; Case 3: more axes, e.g. (batch, seq_len, d_model): every
     ;; vector along the last axis is normalized as a row of a matrix.
     ((> ndim 2)
      (let ((d-model (last x-shape)))
        (reshape (rmsnorm (reshape x (list (quotient (apply * x-shape) d-model) d-model))
                          weight epsilon: epsilon)
                 x-shape)))

     (else
      (error 'rmsnorm
             (format #f "RMSNorm needs at least one axis, got ~AD" ndim))))))
  
  ; Normalized dot product (cosine similarity)
  (define (cosine-similarity a b)
    "Cosine similarity: (a \\dot b) / (||a|| * ||b||)"
    (let* ((dot-ab (dot-op a b))
           (dot-aa (dot-op a a))
           (dot-bb (dot-op b b))
           
           ;; Extract scalar values
           (dtype (tensor-dtype a))
           (ab (with-dtype dtype (elt-ref (tensor-data dot-ab) 0)))
           (aa (with-dtype dtype (elt-ref (tensor-data dot-aa) 0)))
           (bb (with-dtype dtype (elt-ref (tensor-data dot-bb) 0)))
           
           ;; Compute cosine similarity
           (norm-a (sqrt aa))
           (norm-b (sqrt bb))
           (cos-sim (/ ab (* norm-a norm-b)))
           
           (result-data (with-dtype dtype (vec0 cos-sim))))
      
      (make-base-tensor result-data '(1) dtype #f)))

  ;; L2 normalization
  
  (define (l2-normalize tensor #!key (axis #f) (epsilon 1e-8))
    "L2 normalization with axis support.
   
     Args:
       tensor: Input tensor
       axis: Axis along which to normalize
             - If #f (default): normalize entire tensor (legacy behavior)
             - If integer: normalize along that axis
       epsilon: Small value to avoid division by zero
   
     Returns:
       Normalized tensor where ||output||_2 = 1 along specified axis"
  
    (let* ((dtype (tensor-dtype tensor))
           (shape (tensor-shape tensor))
           (ndim (length shape))
           (data (tensor-data tensor))
           (requires-grad? (tensor-requires-grad? tensor)))
      
      (cond
       ;; Case 1: Normalize entire tensor (backward compatible)
       ((not axis)
        (let* ((n (vector-length-for-dtype data dtype))
               (norm-squared (with-dtype dtype (dot n data data)))
               (norm (sqrt (+ norm-squared epsilon)))
               (result-data (with-dtype dtype (vec n 0.0))))
          
          (with-dtype dtype
                      (copy-to result-data data)
                      (scal! n (/ 1.0 norm) result-data))
          
          (let ((result (make-base-tensor result-data shape dtype requires-grad?)))
            
            (when requires-grad?
              (set-backward-fn!
               result
               (lambda ()
                 (let ((grad-out (tensor-grad result)))
                   ;; Gradient: (grad_out - (result · grad_out) * result) / norm
                   (let* ((dot-prod (with-dtype dtype (dot n grad-out result-data)))
                          (grad-in (with-dtype dtype (vec n 0.0))))
                     
                     (with-dtype dtype
                                 (copy-to grad-in grad-out)
                                 (axpy! n (- dot-prod) result-data grad-in)
                                 (scal! n (/ 1.0 norm) grad-in))
                     
                     (add-to-grad! tensor grad-in))))
               (list tensor)))
            
            result)))
       
       ;; Case 2: 2D tensor, normalize along axis
       ((and (= ndim 2) axis)
        (let ((axis-norm (if (< axis 0) (+ ndim axis) axis)))
          
          (unless (and (>= axis-norm 0) (< axis-norm ndim))
            (error 'l2-normalize (format #f "Axis ~A out of range for ~AD tensor" axis ndim)))
          
          (let ((n-rows (car shape))
                (n-cols (cadr shape)))
            
            (cond
             ;; Normalize along columns (each row becomes unit vector)
             ((= axis-norm 1)
              (let ((result-data (with-dtype dtype (vec (* n-rows n-cols) 0.0)))
                    (norms (with-dtype dtype (vec n-rows 0.0))))
                
                (with-dtype dtype
                            (do ((row 0 (+ row 1)))
                                ((= row n-rows))
                              
                              (let ((offset (* row n-cols))
                                    (row-data (vec n-cols 0.0)))
                                
                                ;; Extract row
                                (copy-to row-data data Xoffset: offset size: n-cols)
                                
                                ;; Compute norm
                                (let ((norm-squared (dot n-cols row-data row-data)))
                                  (let ((norm (sqrt (+ norm-squared epsilon))))
                                    (elt-set! norms row norm)
                                    
                                    ;; Normalize and copy back
                                    (scal! n-cols (/ 1.0 norm) row-data)
                                    (copy-to result-data row-data Yoffset: offset size: n-cols))))))
                
                (let ((result (make-base-tensor result-data shape dtype requires-grad?)))
                  
                  (when requires-grad?
                    (set-backward-fn!
                     result
                     (lambda ()
                       (let ((grad-out (tensor-grad result))
                             (grad-in (with-dtype dtype (vec (* n-rows n-cols) 0.0))))
                         
                         (with-dtype dtype
                                     (do ((row 0 (+ row 1)))
                                         ((= row n-rows))
                                       
                                       (let ((offset (* row n-cols))
                                             (grad-row (vec n-cols 0.0))
                                             (result-row (vec n-cols 0.0))
                                             (norm (elt-ref norms row)))
                                         
                                         (copy-to grad-row grad-out Xoffset: offset size: n-cols)
                                         (copy-to result-row result-data Xoffset: offset size: n-cols)
                                         
                                         ;; Compute gradient for this row
                                         (let ((dot-prod (dot n-cols grad-row result-row))
                                               (grad-row-in (vec n-cols 0.0)))
                                           
                                           (copy-to grad-row-in grad-row)
                                           (axpy! n-cols (- dot-prod) result-row grad-row-in)
                                           (scal! n-cols (/ 1.0 norm) grad-row-in)
                                           
                                           (copy-to grad-in grad-row-in Yoffset: offset size: n-cols)))))
                         
                         (add-to-grad! tensor grad-in)))
                     (list tensor)))
                  
                  result)))
             
           ;; Normalize along rows (each column becomes unit vector)
             ((= axis-norm 0)
              (let ((result-data (with-dtype dtype (vec (* n-rows n-cols) 0.0)))
                    (norms (with-dtype dtype (vec n-cols 0.0))))
                
                (with-dtype dtype
                            (do ((col 0 (+ col 1)))
                                ((= col n-cols))
                              
                              ;; Extract column
                              (let ((col-data (vec n-rows 0.0)))
                                (do ((row 0 (+ row 1)))
                                    ((= row n-rows))
                                  (elt-set! col-data row
                                            (elt-ref data (+ (* row n-cols) col))))
                                
                                ;; Compute norm
                                (let ((norm-squared (dot n-rows col-data col-data)))
                                  (let ((norm (sqrt (+ norm-squared epsilon))))
                                    (elt-set! norms col norm)
                                    
                                    ;; Normalize and scatter back
                                    (scal! n-rows (/ 1.0 norm) col-data)
                                    (do ((row 0 (+ row 1)))
                                        ((= row n-rows))
                                      (elt-set! result-data (+ (* row n-cols) col)
                                                (elt-ref col-data row))))))))
                
                (let ((result (make-base-tensor result-data shape dtype requires-grad?)))
                  
                  (when requires-grad?
                    (set-backward-fn!
                     result
                     (lambda ()
                       (let ((grad-out (tensor-grad result))
                             (grad-in (with-dtype dtype (vec (* n-rows n-cols) 0.0))))
                         
                         (with-dtype dtype
                                     (do ((col 0 (+ col 1)))
                                         ((= col n-cols))
                                       
                                       (let ((grad-col (vec n-rows 0.0))
                                             (result-col (vec n-rows 0.0))
                                             (norm (elt-ref norms col)))
                                         
                                         ;; Extract columns
                                         (do ((row 0 (+ row 1)))
                                             ((= row n-rows))
                                           (elt-set! grad-col row
                                                     (elt-ref grad-out (+ (* row n-cols) col)))
                                           (elt-set! result-col row
                                                     (elt-ref result-data (+ (* row n-cols) col))))
                                         
                                         ;; Compute gradient
                                         (let ((dot-prod (dot n-rows grad-col result-col))
                                               (grad-col-in (vec n-rows 0.0)))
                                           
                                           (copy-to grad-col-in grad-col)
                                           (axpy! n-rows (- dot-prod) result-col grad-col-in)
                                           (scal! n-rows (/ 1.0 norm) grad-col-in)
                                           
                                           ;; Scatter back
                                           (do ((row 0 (+ row 1)))
                                               ((= row n-rows))
                                             (elt-set! grad-in (+ (* row n-cols) col)
                                                       (elt-ref grad-col-in row)))))))
                         
                         (add-to-grad! tensor grad-in)))
                     (list tensor)))
                  
                  result)))))))
        
        (else
         (error 'l2-normalize 
                (format #f "L2 normalization with axis not yet implemented for ~AD tensors" 
                        ndim))))
       ))
    
  
  ;; Helper functions for tensor creation
  (define (vector-length-for-dtype vec dtype)
    (case dtype
      ((f32) (f32vector-length vec))
      ((f64) (f64vector-length vec))))
  
  (define (tensor->list tensor)
    (let* ((data (tensor-data tensor))
           (dtype (tensor-dtype tensor))
           (n (vector-length-for-dtype data dtype)))
      (case dtype
        ((f32) (f32vector->list data))
        ((f64) (f64vector->list data)))
      ))

  (define (flatten-tensor tensor)
    "Flatten a multi-dimensional tensor to 1D"
    (let* ((shape (tensor-shape tensor))
           (total-size (apply * shape)))
      (reshape tensor (list total-size))))

  (define (strict-slice-tensor tensor start length)
    "Extract a slice of a tensor along the first dimension.
     
     Args:
       tensor: Input tensor with shape (n, ...)
       start: Starting index
       length: Number of elements to extract
       
     Returns:
       Tensor with shape (length, ...)"
    (let* ((dtype (tensor-dtype tensor))
           (shape (tensor-shape tensor))
           (n (car shape))
           (rest-shape (cdr shape))
           (rest-size (apply * rest-shape)))
      
      (unless (and (>= start 0) (< start n))
        (error 'sub (format #f "Start index ~A out of bounds [0, ~A)" start n)))
      
      (unless (and (> length 0) (<= (+ start length) n))
        (error 'sub (format #f "Slice [~A:~A] out of bounds for dimension ~A" 
                           start (+ start length) n)))
      
      (let* ((slice-size (* length rest-size))
             (start-offset (* start rest-size))
             (data (tensor-data tensor))
             (slice-data (with-dtype dtype (vec slice-size 0.0)))
             (requires-grad? (tensor-requires-grad? tensor)))
        
        ;; Copy slice
        (with-dtype dtype (copy-to slice-data data Xoffset: start-offset size: slice-size))
        
        (let ((result (make-base-tensor slice-data 
                                        (cons length rest-shape)
                                        dtype
                                        requires-grad?)))
          
          ;; Set up gradient backpropagation
          (when requires-grad?
            (set-backward-fn! result
                              (lambda ()
                (let ((grad-out (tensor-grad result))
                      (grad-in (with-dtype dtype 
                                           (vec (vector-length-for-dtype data dtype) 0.0))))
                  
                  ;; Copy gradients back to original positions
                  (with-dtype dtype
                              (copy-to grad-in grad-out Yoffset: start-offset
                                       size: slice-size))
                  
                  (add-to-grad! tensor grad-in)))
                              (list tensor)))
          
          result))
      ))

  (define (squeeze tensor #!key (axis #f))
    "Remove dimensions of size 1 from tensor shape.
   
     Args:
       tensor: Input tensor
       axis: Optional specific axis to squeeze (must have size 1)
             If #f (default), squeeze all dimensions with size 1
   
     Returns:
       Tensor with singleton dimensions removed"
  
    (let* ((dtype (tensor-dtype tensor))
           (old-shape (tensor-shape tensor))
           (data (tensor-data tensor))
           (requires-grad? (tensor-requires-grad? tensor)))
    
      (let* ((new-shape 
              (if axis
                  ;; Squeeze specific axis
                  (let ((axis-norm (if (< axis 0) (+ (length old-shape) axis) axis)))
                    (unless (and (>= axis-norm 0) (< axis-norm (length old-shape)))
                      (error 'squeeze (format #f "Axis ~A out of range" axis)))
                    (unless (= (list-ref old-shape axis-norm) 1)
                      (error 'squeeze (format #f "Cannot squeeze axis ~A with size ~A" 
                                              axis (list-ref old-shape axis-norm))))
                    (append (take old-shape axis-norm)
                            (drop old-shape (+ axis-norm 1))))
                  ;; Squeeze all size-1 dimensions
                  (filter (lambda (dim) (> dim 1)) old-shape)))
             ;; Handle edge case: all dimensions squeezed -> scalar (1,)
             (new-shape (if (null? new-shape) '(1) new-shape)))
        
        (reshape tensor new-shape))
      ))
  
  (define (print-tensor tensor)
    (printf "Tensor(dtype=~a, shape=~a, requires_grad=~a)\n"
            (tensor-dtype tensor)
            (tensor-shape tensor)
            (tensor-requires-grad? tensor))
    (printf "  data: ~a\n" (tensor->list tensor))
    (when (tensor-grad tensor)
      (let* ((grad (tensor-grad tensor))
             (dtype (tensor-dtype tensor))
             (n (vector-length-for-dtype grad dtype)))
        (printf "  grad: ~a\n"
                (case dtype
                  ((f32) (f32vector->list grad))
                  ((f64) (f64vector->list grad))))
        ))
    )
  
  (define (f64vector-fold f x0 v . rest)
    (let ((n   (f64vector-length v))
	  (vs  (cons v rest)))
      (let loop ((i 0) (ax x0))
        (if (= i n)
            ax
            (loop (+ i 1)
                  (apply f (append (map (lambda (v) (f64vector-ref v i)) vs)
                                   (list ax))))))))

  (define (f32vector-fold f x0 v . rest)
    (let ((n   (f32vector-length v))
	  (vs  (cons v rest)))
      (let loop ((i 0) (ax x0))
        (if (= i n)
            ax
            (loop (+ i 1)
                  (apply f (append (map (lambda (v) (f32vector-ref v i)) vs)
                                   (list ax))))))))

  ;; Vector subset
  (define (dsub x start len)
    (subf64vector x start (+ start len)))
  (define (ssub x start len)
    (subf32vector x start (+ start len)))

  ;; Vector copy with offset
  (define (dblit out x #!key (Xoffset 0) (Yoffset 0) (size #f))
    (let ((size1 (or size (- (f64vector-length x) Xoffset))))
      (dicopy size1 x y: out offsetX: Xoffset offsetY: Yoffset)))
  
  ;; Vector copy with offset
  (define (sblit out x #!key (Xoffset 0) (Yoffset 0) (size #f))
    (let ((size1 (or size (- (f32vector-length x) Xoffset))))
      (sicopy size1 x y: out offsetX: Xoffset offsetY: Yoffset)))


  ;;; ==================================================================
  ;;; Operations protocol
  ;;;
  ;;; The arithmetic, matrix, activation and normalization functions
  ;;; above work on strict tensors.  Other kinds of tensor (the lazy
  ;;; tensors of nanograd-array-morphisms) provide their own versions as
  ;;; methods of the YASOS operations below.  Each public function, for
  ;;; example add, runs the strict code when every tensor argument is
  ;;; strict.  Otherwise it calls the operation on the first tensor
  ;;; argument that is not strict, passing all the original arguments
  ;;; in their original order, so a method sees the same arguments as
  ;;; the strict function.  An operation without a method for that kind
  ;;; signals an error rather than reading the tensor's data eagerly,
  ;;; which would cut it off from its graph.
  ;;; ==================================================================

  (define (non-strict-tensor? x)
    (and (tensor? x) (not (strict-tensor? x))))

  (define (dispatching-tensor . args)
    "The first argument in ARGS that is a tensor but not a strict tensor."
    (find non-strict-tensor? args))

  (define (require-strict-tensors who . args)
    "Signals an error when an argument in ARGS is a tensor that is not
     strict.  Functions that read tensor data directly and have no version
     for other kinds of tensor call it, so that such a tensor is not
     realized eagerly and cut off from its graph."
    (for-each (lambda (x)
                (when (non-strict-tensor? x)
                  (error who "expects strict tensors; there is no version for this kind of tensor"
                         (tensor-shape x))))
              args))

  (define (no-method who t)
    (error who "operation not provided by this kind of tensor" t))

  (define-operation (tensor-add t a b) (no-method 'add t))
  (define-operation (tensor-sub t a b) (no-method 'sub t))
  (define-operation (tensor-mul t a b) (no-method 'mul t))
  (define-operation (tensor-matmul t a b) (no-method 'matmul-op t))
  (define-operation (tensor-scale t x scalar) (no-method 'scale-op t))
  (define-operation (tensor-relu t x) (no-method 'relu t))
  (define-operation (tensor-tanh t x) (no-method 'tanh-op t))
  (define-operation (tensor-sigmoid t x) (no-method 'sigmoid t))
  (define-operation (tensor-gelu t x) (no-method 'gelu t))
  (define-operation (tensor-silu t x) (no-method 'silu t))
  (define-operation (tensor-softmax t . arguments) (no-method 'softmax t))
  (define-operation (tensor-log-softmax t . arguments) (no-method 'log-softmax t))
  (define-operation (tensor-rmsnorm t . arguments) (no-method 'rmsnorm t))
  (define-operation (tensor-slice t x start length) (no-method 'slice-tensor t))

  (define (both-strict? a b)
    (and (strict-tensor? a) (strict-tensor? b)))

  (define (add a b)
    "Element-wise sum of A and B, tensors with the same number of
     elements; the result has the shape of A."
    (if (both-strict? a b)
        (strict-add a b)
        (tensor-add (dispatching-tensor a b) a b)))

  (define (sub a b)
    "Element-wise difference A - B, as add."
    (if (both-strict? a b)
        (strict-sub a b)
        (tensor-sub (dispatching-tensor a b) a b)))

  (define (mul a b)
    "Element-wise product of A and B, as add."
    (if (both-strict? a b)
        (strict-mul a b)
        (tensor-mul (dispatching-tensor a b) a b)))

  (define (matmul-op a b)
    "Matrix product of A and B: matrix times matrix, or matrix times
     vector."
    (if (both-strict? a b)
        (strict-matmul-op a b)
        (tensor-matmul (dispatching-tensor a b) a b)))

  (define (batched-matmul a b)
    "Products of matching matrices: for A (N, m, k) and B (N, k, n), the
     (N, m, n) tensor whose matrix i is A_i B_i.  The gradients are
     dA_i = dC_i B_i^T and dB_i = A_i^T dC_i.  Each product is one GEMM on
     copies of the two matrices; strict tensors only."
    (require-strict-tensors 'batched-matmul a b)
    (assert (eq? (tensor-dtype a) (tensor-dtype b)))
    (let ((shape-a (tensor-shape a))
          (shape-b (tensor-shape b)))
      (unless (and (= (length shape-a) 3) (= (length shape-b) 3)
                   (= (car shape-a) (car shape-b))
                   (= (caddr shape-a) (cadr shape-b)))
        (error 'batched-matmul "expected shapes (N, m, k) and (N, k, n)" shape-a shape-b))
      (let* ((dtype (tensor-dtype a))
             (N (car shape-a)) (m (cadr shape-a)) (k (caddr shape-a)) (n (caddr shape-b))
             (data-a (tensor-data a))
             (data-b (tensor-data b))
             (out (with-dtype dtype (vec (* N m n) 0.0)))
             (requires-grad? (or (tensor-requires-grad? a) (tensor-requires-grad? b))))
        ;; For each i: copies the i-th blocks of X (size sx) and Y (size
        ;; sy) to scratch vectors, calls (PRODUCT x y z) with a zeroed
        ;; scratch Z of size sz, and adds Z to the i-th block of RESULT.
        (define (each-product X sx Y sy RESULT sz product)
          (let ((x (with-dtype dtype (vec sx 0.0)))
                (y (with-dtype dtype (vec sy 0.0)))
                (z (with-dtype dtype (vec sz 0.0))))
            (do ((i 0 (+ i 1))) ((= i N))
              (with-dtype dtype
                (copy-to x X Xoffset: (* i sx) size: sx)
                (copy-to y Y Xoffset: (* i sy) size: sy))
              (product x y z)
              (with-dtype dtype
                (do ((j 0 (+ j 1))) ((= j sz))
                  (let ((r (+ (* i sz) j)))
                    (elt-set! RESULT r (+ (elt-ref RESULT r) (elt-ref z j)))))))))
        (each-product data-a (* m k) data-b (* k n) out (* m n)
                      (lambda (x y z)
                        (with-dtype dtype
                          (gemm! RowMajor NoTrans NoTrans m n k 1.0 x y 0.0 z
                                 lda: k ldb: n ldc: n))))
        (let ((result (make-base-tensor out (list N m n) dtype requires-grad?)))
          (when requires-grad?
            (set-backward-fn!
             result
             (lambda ()
               (let ((g (tensor-grad result)))
                 (when (tensor-requires-grad? a)
                   (let ((ga (with-dtype dtype (vec (* N m k) 0.0))))
                     ;; dA_i (m, k) = dC_i (m, n) B_i^T
                     (each-product g (* m n) data-b (* k n) ga (* m k)
                                   (lambda (x y z)
                                     (with-dtype dtype
                                       (gemm! RowMajor NoTrans Trans m k n 1.0 x y 0.0 z
                                              lda: n ldb: n ldc: k))))
                     (add-to-grad! a ga)))
                 (when (tensor-requires-grad? b)
                   (let ((gb (with-dtype dtype (vec (* N k n) 0.0))))
                     ;; dB_i (k, n) = A_i^T (k, m) dC_i (m, n)
                     (each-product data-a (* m k) g (* m n) gb (* k n)
                                   (lambda (x y z)
                                     (with-dtype dtype
                                       (gemm! RowMajor Trans NoTrans k n m 1.0 x y 0.0 z
                                              lda: k ldb: n ldc: n))))
                     (add-to-grad! b gb)))))
             (list a b)))
          result))))

  (define (scale-op tensor scalar)
    "TENSOR times the number SCALAR."
    (if (strict-tensor? tensor)
        (strict-scale-op tensor scalar)
        (tensor-scale tensor tensor scalar)))

  (define (relu x)
    "Rectified linear unit, max(x, 0), element-wise."
    (if (strict-tensor? x) (strict-relu x) (tensor-relu x x)))

  (define (tanh-op x)
    "Hyperbolic tangent, element-wise."
    (if (strict-tensor? x) (strict-tanh-op x) (tensor-tanh x x)))

  (define (sigmoid x)
    "Logistic function 1 / (1 + exp(-x)), element-wise."
    (if (strict-tensor? x) (strict-sigmoid x) (tensor-sigmoid x x)))

  (define (gelu x)
    "GeLU with the tanh approximation, element-wise."
    (if (strict-tensor? x) (strict-gelu x) (tensor-gelu x x)))

  (define (silu x)
    "SiLU (swish), x sigmoid(x), element-wise."
    (if (strict-tensor? x) (strict-silu x) (tensor-silu x x)))

  (define (softmax x . options)
    "Softmax of X along an axis; the keyword axis: selects it (default
     -1, the last)."
    (if (strict-tensor? x)
        (apply strict-softmax x options)
        (apply tensor-softmax x x options)))

  (define (log-softmax x . options)
    "Logarithm of the softmax of X along an axis, computed stably; the
     keyword axis: selects it (default -1)."
    (if (strict-tensor? x)
        (apply strict-log-softmax x options)
        (apply tensor-log-softmax x x options)))

  (define (slice-tensor tensor start length)
    "The LENGTH entries of TENSOR along its first axis from START, a
     tensor of shape (length, ...)."
    (if (strict-tensor? tensor)
        (strict-slice-tensor tensor start length)
        (tensor-slice tensor tensor start length)))

  (define (rmsnorm x weight . options)
    "RMSNorm of every vector of X along its last axis, times WEIGHT:
     x / sqrt(mean(x^2) + epsilon) * weight.  The keyword epsilon: is
     the epsilon (default 1e-5)."
    (if (both-strict? x weight)
        (apply strict-rmsnorm x weight options)
        (apply tensor-rmsnorm (dispatching-tensor x weight) x weight options)))

) ;; end module
