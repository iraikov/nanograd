;;;; device-train.scm - training state kept on a compute device
;;;
;;; A training state holds what a training loop changes from step to
;;; step, on one device: the parameters, the optimizer's state (Adam's
;;; moments, SGD's velocity, RMSprop's averages), and optionally an
;;; exponential moving average (EMA) of the parameters.  Each is a device
;;; array (array-morphisms-device-array) for the whole run.  The host
;;; tensors the state was made from are copies taken at known times
;;; (device-train-sync!), never mirrors kept up to date.
;;;
;;; One update step runs as one compiled function on the device, the
;;; update function.  From the parameters, their gradients, the optimizer
;;; state and the EMA it computes, in this order:
;;;
;;;   1. with max-grad-norm or grad-norm, the global norm of the
;;;      gradients, sqrt(sum of g^2 over every element of every
;;;      gradient), returned as the output grad-norm;
;;;   2. with max-grad-norm, every gradient scaled by max-grad-norm / norm
;;;      when the norm is larger (clip-gradients-by-norm! of
;;;      nanograd-training);
;;;   3. the optimizer's update of each parameter and its state;
;;;   4. with learning-rate-scales, each parameter's update scaled by its
;;;      factor: p_before + f (p_after - p_before);
;;;   5. with ema-decay d, each EMA parameter e := d e + (1 - d) p.
;;;
;;; The new parameters, state and EMA are written over the device arrays
;;; of the old ones (donation), so the device keeps one copy of each.
;;; The values that change from step to step, such as the learning rate
;;; and Adam's bias corrections, are an argument of the function, not
;;; constants compiled into it.
;;;
;;; The arithmetic is that of nanograd's optimizers written element by
;;; element: each step of an update is computed in double precision and
;;; rounded as storing it in the parameter's dtype rounds it, in the order
;;; of operations of optimizer.scm, nanograd-training's clipping and the
;;; EMA of nanograd-trm.  For Adam with parameter p, gradient g, moments m
;;; and v at step t:
;;;
;;;   g := g + wd p                  (Adam, when wd > 0)
;;;   p := (1 - lr wd) p             (AdamW, when wd > 0)
;;;   m := b1 m,  then  m := m + (1 - b1) g
;;;   v := b2 v,  then  v := v + ((1 - b2) g) g
;;;   p := p - (lr (m / bc1)) / (sqrt(v / bc2) + eps)
;;;
;;; with bc1 = 1 - b1^t and bc2 = 1 - b2^t.  (The host optimizers do some
;;; of these steps with BLAS calls, which may round differently, for
;;; example with a fused multiply-add.)
;;;
;;; Everything goes through the backend-agnostic interface of
;;; array-morphisms, so the same state trains on the host device and on
;;; any device whose backend the application registered.
;;;
;;;   (define st (make-device-train-state dev `((vars . ,vars)) opt
;;;                                       max-grad-norm: 1.0 ema-decay: 0.999))
;;;   (device-train-update! st grads)    ; grads from am-function-call/async
;;;   (device-train-sync! st)            ; parameters and moments to the host
;;;
;;; The update can also run inside a compiled function's own call: a step
;;; function (device-train-place, device-train-step/async!) is the
;;; function with the update appended to its program (update: of
;;; make-ssa-function), so that one call computes the loss, the gradients
;;; and the new state, and the gradients never leave the program.  Its
;;; arguments and outputs for the update are named update/kind/leaf
;;; (update/m/vars/params/w), update/hyper and, when the norm is
;;; computed, update/grad-norm.
;;;
;;; A device trainer (make-am-device-trainer) runs the whole step of a
;;; compiled function (make-am-function) without waiting for the device:
;;; one call of its step function, or with fused-update: #f the call on
;;; the state's parameters and then the update function.
;;;
;;; A row gather (make-device-row-gather) selects rows of device arrays
;;; on their device, for loops whose batch shrinks, such as the problems
;;; still active in a batch of a recursive model.

(module nanograd-device-train

  (;; training state
   make-device-train-state device-train-state?
   device-train-update! device-train-arrays device-train-ema-arrays
   device-train-trained-names device-train-step-count device-train-device
   device-train-sync! device-train-load! device-train-ema-get
   device-train-update-function
   device-train-place device-train-step/async!

   ;; a training loop for one compiled function
   make-am-device-trainer am-device-trainer? am-device-trainer-step!
   am-device-trainer-state am-device-trainer-sync! am-device-trainer-step-function

   ;; rows of device arrays
   make-device-row-gather)

  (import scheme
          (chicken base)
          (chicken format)
          (only (chicken string) string-intersperse)
          srfi-1
          srfi-4
          yasos
          (only array-morphisms-core make-morphism morph-from-list array-morphism? concrete-array?)
          (only array-morphisms-basic-ops morph+ morph- morph* morph/ morph-sqrt morph-cast
                morph-where morph> morph-reduce)
          (only array-morphisms-structural-ops morph-slice morph-reshape)
          (only array-morphisms-grad var-value var-gather)
          (only array-morphisms-function make-ssa-function ssa-function-call/async)
          (only array-morphisms-ssa segop-fusion)
          (only array-morphisms-device-array device? host-device? device-label device-put device-copy device-get
                device-array? device-array-shape device-array-dtype device-array-device
                device-array-free! device-array-live? block-until-ready!)
          nanograd-autograd
          nanograd-optimizer
          (only nanograd-array-morphisms am-binding-leaves am-function? am-function-place
                am-function-call/async am-function-scalar-output
                am-function-trace-with-arguments? am-function-specialized?
                am-function-with-update am-function-placed-function))

  ;;; ================================================================
  ;;; Helpers
  ;;; ================================================================

  (define (alist-value alist key default)
    (let ((e (assq key alist))) (if e (cdr e) default)))

  ;; A procedure (name kind leaf) that returns (make kind leaf) and
  ;; remembers it, so that a training loop builds each argument and output
  ;; name once.  KIND is a string, LEAF a symbol or #f.
  (define (remembered-names make)
    (let ((by-kind '()))
      (lambda (kind leaf)
        (let* ((e (or (assoc kind by-kind)
                      (let ((e (list kind))) (set! by-kind (cons e by-kind)) e)))
               (hit (assq leaf (cdr e))))
          (if hit
              (cdr hit)
              (let ((n (make kind leaf)))
                (set-cdr! e (cons (cons leaf n) (cdr e)))
                n))))))

  ;; prefix/name, for the string prefix and the symbol name.
  (define prefixed
    (let ((names (remembered-names
                  (lambda (prefix name) (string->symbol (string-append prefix "/" (symbol->string name)))))))
      (lambda (prefix name) (names prefix name))))

  ;; The host array over the data of tensor t, sharing its vector.
  (define (tensor-array t)
    (make-morphism (tensor-data t) (tensor-shape t) (tensor-dtype t)))

  ;; The host array a value given for a leaf stands for: a tensor's data,
  ;; or an array as it is.
  (define (host-array who name v)
    (cond ((tensor? v) (tensor-array v))
          ((array-morphism? v) v)
          (else (error who (sprintf "the value for ~a is not a tensor or an array" name)))))

  ;; The part of flat name name after its root: the path of a tree leaf
  ;; (params/l0/weight for vars/params/l0/weight), or the name itself for
  ;; a tensor binding.
  (define (leaf-path name)
    (let* ((s (symbol->string name))
           (i (let loop ((i 0)) (cond ((= i (string-length s)) #f)
                                      ((char=? (string-ref s i) #\/) i)
                                      (else (loop (+ i 1)))))))
      (if i (substring s (+ i 1) (string-length s)) s)))

  ;; The factor of learning-rate-scales for the leaf named name: that of
  ;; the first entry (prefix factor) whose prefix starts one of the
  ;; leaf's names, else 1.  The names are its flat name, its path after
  ;; the root, and for a leaf of the trainable part of a variable tree its
  ;; path inside that part: vars/params/q-head/weight, params/q-head/weight
  ;; and q-head/weight.
  (define (leaf-factor scales name)
    (let* ((path (leaf-path name))
           (starts? (lambda (prefix s) (and (<= (string-length prefix) (string-length s))
                                            (string=? prefix (substring s 0 (string-length prefix))))))
           (names (append (list (symbol->string name) path)
                          (if (starts? "params/" path) (list (substring path 7 (string-length path))) '())))
           (hit (find (lambda (e) (any (lambda (n) (starts? (car e) n)) names)) scales)))
      (if hit (exact->inexact (cadr hit)) 1.0)))

  ;;; ================================================================
  ;;; The update function
  ;;; ================================================================

  ;; The per-step values, the argument hyper of the update function: an
  ;; f64 vector with these entries.
  ;;   0 learning rate          1 1 - b1^t (Adam)      2 1 - b2^t (Adam)
  ;;   3 max-grad-norm          4 EMA decay
  ;;   5 b1 (Adam), momentum (SGD), alpha (RMSprop)
  ;;   6 b2 (Adam), momentum (RMSprop)
  ;;   7 epsilon                8 weight decay
  (define hyper-length 9)

  ;; The form of the update, fixed when the function is compiled:
  ;;   kind        sgd, adam or rmsprop
  ;;   decay?      the weight decay is positive
  ;;   decoupled?  AdamW: the decay scales the parameter
  ;;   momentum?   SGD or RMSprop with a positive momentum
  ;;   nesterov?   SGD with Nesterov momentum
  ;;   clip?       gradients are clipped by their global norm
  ;;   norm?       the global norm is computed and returned (always with clip?)
  ;;   ema?        an EMA is kept
  ;;   leaves      ((name dtype factor state-names) ...)
  (define-record-type update-form
    (make-update-form kind decay? decoupled? momentum? nesterov? clip? norm? ema? leaves)
    update-form?
    (kind form-kind) (decay? form-decay?) (decoupled? form-decoupled?)
    (momentum? form-momentum?) (nesterov? form-nesterov?) (clip? form-clip?)
    (norm? form-norm?) (ema? form-ema?) (leaves form-leaves))

  ;; The outputs of the update of form, an association list.  (value kind
  ;; leaf) is the array the update reads: kind is "p" (the parameter),
  ;; "g" (its gradient), "ema" or the name of a state entry ("m", "v",
  ;; ...), each for leaf, the flat name of a trained leaf; or "hyper",
  ;; with leaf #f, for the per-step values.  (out kind leaf) is the name of
  ;; the output of that kind for leaf, and (out "grad-norm" #f) that of
  ;; the gradients' global norm, an output only when form computes it.
  (define (update-outputs form value out)
      (let* ((arg (lambda (kind leaf) (value kind leaf)))
             (hyper (arg "hyper" #f))
             (h (lambda (i) (morph-slice hyper (list i) (list (+ i 1)))))
             (one (morph-from-list '(1.0) '(1) 'f64))
             (lr (h 0)) (bc1 (h 1)) (bc2 (h 2)) (max-norm (h 3)) (decay (h 4))
             (k5 (h 5)) (k6 (h 6)) (eps (h 7)) (wd (h 8))
             (leaves (form-leaves form))
             (up (lambda (x dt) (if (eq? dt 'f64) x (morph-cast x 'f64))))
             (grads64 (map (lambda (l) (up (arg "g" (car l)) (cadr l))) leaves))
             ;; 1. the global norm, accumulated leaf by leaf.  Each leaf's
             ;; squares are summed as one flat vector, which lets the
             ;; backend add them in any order (a device adds them in
             ;; parallel) rather than one after another.
             (sum-squares (lambda (g) (morph-reduce 'sum (morph-reshape (morph* g g) '(-1)))))
             (norm (and (form-norm? form)
                        (morph-reshape (morph-sqrt (fold (lambda (g acc) (morph+ acc (sum-squares g)))
                                                         (sum-squares (car grads64))
                                                         (cdr grads64)))
                                       '(1))))
             ;; 2. the scale of the clipped gradients
             (scale (and (form-clip? form)
                         (morph-where (morph> norm max-norm) (morph/ max-norm norm) one))))
        (append
         (if norm (list (cons (out "grad-norm" #f) norm)) '())
         (append-map
          (lambda (l g64)
            (let* ((name (car l)) (dt (cadr l)) (factor (caddr l)) (state-names (cadddr l))
                   (store (lambda (x) (if (eq? dt 'f64) x (morph-cast x dt))))
                   (p (up (arg "p" name) dt))
                   (state (map (lambda (s) (up (arg (symbol->string s) name) dt)) state-names))
                   (g (if scale (store (morph* g64 scale)) g64))
                   (new (case (form-kind form)
                          ((adam) (adam-update form p g state lr bc1 bc2 k5 k6 eps wd one store))
                          ((sgd) (sgd-update form p g state lr k5 wd store))
                          ((rmsprop) (rmsprop-update form p g state lr k5 k6 eps wd one store
                                                     (lambda (x) (up x dt))))))
                   (p-new (car new))
                   (p-scaled (if (= factor 1.0)
                                 p-new
                                 (store (morph+ p (morph* (morph-from-list (list factor) '(1) 'f64)
                                                          (morph- (up p-new dt) p))))))
                   (ema (and (form-ema? form)
                             (let ((e (up (arg "ema" name) dt)))
                               (store (morph+ (morph* decay e) (morph* (morph- one decay) (up p-scaled dt))))))))
              (append (list (cons (out "p" name) p-scaled))
                      (map (lambda (s v) (cons (out (symbol->string s) name) v)) state-names (cdr new))
                      (if ema (list (cons (out "ema" name) ema)) '()))))
          leaves grads64))))

  ;; The build procedure of the separate update function of form: its
  ;; arguments and outputs are named kind/leaf (p/vars/params/w), and
  ;; hyper and, when computed, grad-norm.
  (define (update-build form)
    (lambda (args)
      (update-outputs form
                      (lambda (kind leaf)
                        (var-value (cdr (assq (if leaf (prefixed kind leaf) 'hyper) args))))
                      (lambda (kind leaf) (if leaf (prefixed kind leaf) 'grad-norm)))))

  ;; The names of the update's own arguments and outputs inside a step
  ;; function (see device-train-place): update/kind/leaf, update/hyper and
  ;; update/grad-norm.
  (define step-update-name
    (remembered-names
     (lambda (kind leaf)
       (if leaf
           (string->symbol (string-append "update/" kind "/" (symbol->string leaf)))
           (string->symbol (string-append "update/" kind))))))

  ;; The update procedure of form for am-function-with-update: the
  ;; parameters are the step function's own arguments and the gradients
  ;; its gradients.
  (define (step-update form)
    (lambda (args grads)
      (update-outputs form
                      (lambda (kind leaf)
                        (var-value
                         (cdr (cond ((equal? kind "p") (assq leaf args))
                                    ((equal? kind "g") (assq leaf grads))
                                    (else (assq (step-update-name kind leaf) args))))))
                      step-update-name)))

  ;; The state entries of form for each leaf, as kinds: ("m" "v"),
  ;; plus "ema" with an EMA.
  (define (state-kinds form l)
    (append (map state-kind (cadddr l)) (if (form-ema? form) '("ema") '())))

  ;; The string of state name s (m, v, velocity, ...), made once.
  (define state-kind
    (let ((memo '()))
      (lambda (s)
        (cond ((assq s memo) => cdr)
              (else (let ((k (symbol->string s))) (set! memo (cons (cons s k) memo)) k))))))

  ;; Each update procedure takes the parameter p, the gradient g and the
  ;; state as f64 arrays and returns the list (p state ...) of new values,
  ;; each rounded by store to the parameter's dtype.  A rounded value used
  ;; again enters a binary operation with an f64 operand, which computes in
  ;; double precision; a unary operation on it would keep its dtype, so it
  ;; is widened first.
  (define (adam-update form p g state lr bc1 bc2 b1 b2 eps wd one store)
    (let* ((m (car state)) (v (cadr state))
           (g (if (and (form-decay? form) (not (form-decoupled? form)))
                  (store (morph+ g (morph* wd p)))
                  g))
           (p (if (and (form-decay? form) (form-decoupled? form))
                  (store (morph* (morph- one (morph* lr wd)) p))
                  p))
           (m1 (store (morph* b1 m)))
           (m2 (store (morph+ m1 (morph* (morph- one b1) g))))
           (v1 (store (morph* b2 v)))
           (v2 (store (morph+ v1 (morph* (morph* (morph- one b2) g) g))))
           (p2 (store (morph- p (morph/ (morph* lr (morph/ m2 bc1))
                                        (morph+ (morph-sqrt (morph/ v2 bc2)) eps))))))
      (list p2 m2 v2)))

  (define (sgd-update form p g state lr mom wd store)
    (let* ((g (if (form-decay? form) (store (morph+ g (morph* wd p))) g))
           ;; p + (-lr) x, as BLAS axpy writes it; equal to p - lr x.
           (step (lambda (x) (store (morph- p (morph* lr x))))))
      (if (form-momentum? form)
          (let* ((v (car state))
                 (v1 (store (morph* mom v)))
                 (v2 (store (morph+ v1 g))))
            (if (form-nesterov? form)
                (let* ((u1 (store (morph* mom v2)))
                       (u2 (store (morph+ u1 g))))
                  (list (step u2) v2))
                (list (step v2) v2)))
          (list (step g)))))

  (define (rmsprop-update form p g state lr alpha mom eps wd one store widen)
    (let* ((g (if (form-decay? form) (store (morph+ g (morph* wd p))) g))
           (v (car state))
           (v1 (store (morph* alpha v)))
           (v2 (store (morph+ v1 (morph* (morph* (morph- one alpha) g) g))))
           ;; The square root of the stored average, in double precision.
           (step (morph/ (morph* lr g) (morph+ (morph-sqrt (widen v2)) eps))))
      (if (form-momentum? form)
          (let* ((b (cadr state))
                 (b-new (morph+ (morph* mom b) step)))
            ;; The parameter takes the new momentum before it is rounded.
            (list (store (morph- p b-new)) v2 (store b-new)))
          (list (store (morph- p step)) v2))))

  ;; The update function of form, with every output donated to the
  ;; argument of the same name.
  (define (make-update-function form name)
    (let ((donated (append-map (lambda (l)
                                 (append (list (prefixed "p" (car l)))
                                         (map (lambda (s) (prefixed (symbol->string s) (car l))) (cadddr l))
                                         (if (form-ema? form) (list (prefixed "ema" (car l))) '())))
                               (form-leaves form))))
      (make-ssa-function (update-build form)
                         name: name
                         donate: (map (lambda (n) (cons n n)) donated))))

  ;;; ================================================================
  ;;; The training state
  ;;; ================================================================

  (define-predicate device-train-state?)
  ;; Operations with keyword arguments are procedures over these.
  (define-operation (%device-train-update! st grads learning-rate ema-decay))
  (define-operation (device-train-arrays st))
  (define-operation (device-train-ema-arrays st))
  (define-operation (device-train-trained-names st))
  (define-operation (device-train-step-count st))
  (define-operation (device-train-device st))
  (define-operation (%device-train-sync! st params? optimizer?))
  (define-operation (%device-train-load! st ema))
  (define-operation (device-train-ema-get st))
  (define-operation (device-train-update-function st))
  (define-operation (device-train-place st f bindings))
  (define-operation (%device-train-step/async! st placed fetch replace learning-rate ema-decay))

  (define (device-train-update! st grads #!key (learning-rate #f) (ema-decay #f))
    (%device-train-update! st grads learning-rate ema-decay))
  (define (device-train-sync! st #!key (params #t) (optimizer #t))
    (%device-train-sync! st params optimizer))
  (define (device-train-load! st #!key (ema #f))
    (%device-train-load! st ema))
  (define (device-train-step/async! st placed #!key (fetch '()) (replace '()) (learning-rate #f) (ema-decay #f))
    (%device-train-step/async! st placed fetch replace learning-rate ema-decay))

  (define (make-device-train-state device params optimizer
                                   #!key (max-grad-norm #f) (grad-norm #f) (ema-decay #f) (ema-init '())
                                   (learning-rate-scales '()) (name 'train-update))
    "A training state on DEVICE for the parameters PARAMS, updated by the
     nanograd optimizer OPTIMIZER (make-sgd, make-adam, make-adamw or
     make-rmsprop).

     PARAMS is an association list from argument names to tensors or
     variable trees, as bound to a compiled function.  Every tensor leaf
     is copied to DEVICE once, as a device array named by its flat name
     (see am-binding-leaves).  The leaves whose tensors require grad are
     trained; OPTIMIZER must update each of them, and its buffers (zeros
     for a new optimizer, or a restored state) are copied to DEVICE too.

     MAX-GRAD-NORM, when a number, clips the gradients to that global norm.
     The update computes the gradients' global norm, and returns it, only
     with MAX-GRAD-NORM or with GRAD-NORM true; otherwise the operations
     below return #f in its place, and the update does less work.
     EMA-DECAY, when a number, keeps an EMA of the trained parameters,
     starting from copies of them, or from the arrays or tensors of
     EMA-INIT, an association list from flat names.  LEARNING-RATE-SCALES
     is a list of (prefix factor) lists: a leaf whose flat name (such as
     vars/params/l0/weight), path after the root (params/l0/weight) or
     path inside the trainable part of a variable tree (l0/weight) starts
     with prefix takes factor times the update the optimizer gives it, the
     first match winning.  NAME
     names the update function in messages.

     Operations:
       (device-train-update! st grads #!key learning-rate ema-decay)
           queues one update with GRADS, an association list from flat
           names to device arrays of DEVICE holding every trained leaf's
           gradient (am-function-call/async gives them), and returns the
           gradients' global norm before clipping as an array future (#f
           when the state does not compute the norm).  It
           does not wait for the device; the gradients are only read.
           LEARNING-RATE, when given, becomes the optimizer's learning rate
           first; EMA-DECAY replaces the state's EMA decay for this update
           only (an error when the state keeps no EMA).
       (device-train-arrays st)       ((flat-name . device array) ...) of
                                      every leaf, current after updates
       (device-train-ema-arrays st)   the same for the EMA, () without one
       (device-train-trained-names st)
       (device-train-step-count st)   updates so far (Adam's t)
       (device-train-device st)
       (device-train-sync! st #!key (params #t) (optimizer #t))
           copies the parameters into the data of their tensors and the
           optimizer state into the optimizer's buffers, waiting for the
           updates queued, and sets the optimizer's step count
       (device-train-ema-get st)      ((flat-name . host array) ...) of the EMA
       (device-train-load! st #!key ema)
           copies the tensors' data and the optimizer's buffers to new
           device arrays after the caller changed them (EMA, when given,
           as for EMA-INIT), once the updates queued have finished
       (device-train-update-function st)  the compiled update function
       (device-train-place st f bindings)
           places BINDINGS (as for am-function-place) for a step function:
           F, a compiled function (make-am-function) whose wrt holds the
           trained leaves, with the update folded into it, so that one
           call computes the gradients and updates the state with them.
           BINDINGS must bind the state's parameters; their leaves take
           the state's device arrays.  The step function is made once for
           each F (am-function-with-update) and compiles separately from F.
       (device-train-step/async! st placed #!key fetch replace learning-rate ema-decay)
           calls the step function on PLACED (from device-train-place)
           with the state's current arrays and the values of REPLACE (as
           for am-function-call/async; an entry for a parameter replaces
           the state's device array for this call, as a host array does
           for the trace of a function traced on its arguments), without
           waiting, and returns three values: F's outputs (device arrays,
           or array futures for the names in FETCH), the gradients' global
           norm before clipping as an array future (#f when the state does
           not compute the norm), and the completion.
           LEARNING-RATE and EMA-DECAY are as for device-train-update!.
           The gradients never leave the device."
    (unless (device? device) (error 'make-device-train-state "the device argument is not a device" device))
    (let ((rule (optimizer-update-rule optimizer)))
      (unless rule
        (error 'make-device-train-state "the optimizer gives no update rule (optimizer-update-rule)"))
      (unless (and (list? params) (every (lambda (b) (and (pair? b) (symbol? (car b)))) params))
        (error 'make-device-train-state "params must be an association list from argument names to tensors or variable trees"))
      (let* ((kind (alist-value rule 'kind #f))
             (state-names (alist-value rule 'state '()))
             (leaves (append-map (lambda (b)
                                   (if (tensor? (cdr b)) (list b) (am-binding-leaves b)))
                                 params))
             (trained (filter (lambda (l) (tensor-requires-grad? (cdr l))) leaves))
             (opt-params (optimizer-parameters optimizer))
             (positions (map (lambda (l)
                               (or (list-index (lambda (p) (eq? p (cdr l))) opt-params)
                                   (error 'make-device-train-state
                                          (sprintf "the optimizer does not update the parameter ~a" (car l)))))
                             trained))
             (_ (for-each (lambda (l)
                            (unless (memq (tensor-dtype (cdr l)) '(f32 f64))
                              (error 'make-device-train-state
                                     (sprintf "the parameter ~a is ~a; only f32 and f64 parameters are trained"
                                              (car l) (tensor-dtype (cdr l))))))
                          trained))
             (decay (exact->inexact (alist-value rule 'weight-decay 0.0)))
             (momentum (exact->inexact (alist-value rule 'momentum 0.0)))
             (form (make-update-form kind (> decay 0.0) (and (alist-value rule 'decoupled-weight-decay #f) #t)
                                     (> momentum 0.0) (and (alist-value rule 'nesterov #f) #t)
                                     (and max-grad-norm #t) (and (or max-grad-norm grad-norm) #t)
                                     (and ema-decay #t)
                                     (map (lambda (l) (list (car l) (tensor-dtype (cdr l))
                                                            (leaf-factor learning-rate-scales (car l))
                                                            state-names))
                                          trained)))
             (update-fn (make-update-function form name))
             (step (alist-value rule 'step 0))
             (ema-d (and ema-decay (exact->inexact ema-decay)))
             (arrays #f)           ; ((flat-name . device array) ...), every leaf
             (states #f)           ; ((flat-name (state-name . device array) ...) ...)
             (emas '()))           ; ((flat-name . device array) ...)

        (define (put-leaves!)
          (set! arrays (map (lambda (l) (cons (car l) (device-put (tensor-array (cdr l)) device
                                                                  label: (symbol->string (car l)))))
                            leaves)))

        (define (put-states!)
          (let ((buffers (optimizer-buffers optimizer)))
            (set! states
                  (map (lambda (l pos)
                         (let ((bufs (list-ref buffers pos)) (t (cdr l)))
                           (cons (car l)
                                 (map (lambda (s)
                                        (let ((v (alist-value bufs s #f)))
                                          (unless v
                                            (error 'make-device-train-state
                                                   (sprintf "the optimizer has no buffer ~a for ~a" s (car l))))
                                          (cons s (device-put (make-morphism v (tensor-shape t) (tensor-dtype t))
                                                              device
                                                              label: (sprintf "~a of ~a" s (car l))))))
                                      state-names))))
                       trained positions))))

        (define (put-emas! init)
          (set! emas
                (if ema-d
                    (map (lambda (l)
                           (let ((given (assq (car l) init)))
                             (cons (car l)
                                   (if given
                                       (device-put (host-array 'make-device-train-state (car l) (cdr given)) device
                                                   label: (sprintf "EMA of ~a" (car l)))
                                       (device-copy (cdr (assq (car l) arrays))
                                                    label: (sprintf "EMA of ~a" (car l)))))))
                         trained)
                    '())))

        (define (hyper-array lr ema-now)
          (let ((b1 (exact->inexact (alist-value rule 'beta1 0.0)))
                (b2 (exact->inexact (alist-value rule 'beta2 0.0))))
            (make-morphism
             (f64vector (exact->inexact lr)
                        (if (eq? kind 'adam) (- 1.0 (expt b1 step)) 0.0)
                        (if (eq? kind 'adam) (- 1.0 (expt b2 step)) 0.0)
                        (if max-grad-norm (exact->inexact max-grad-norm) 0.0)
                        (or ema-now 0.0)
                        (case kind
                          ((adam) b1)
                          ((sgd) momentum)
                          ((rmsprop) (exact->inexact (alist-value rule 'alpha 0.0))))
                        (case kind
                          ((adam) b2)
                          ((rmsprop) momentum)
                          (else 0.0))
                        (exact->inexact (alist-value rule 'epsilon 0.0))
                        decay)
             '(9) 'f64)))

        (define (free-all! entries)
          (for-each (lambda (e) (when (device-array-live? (cdr e)) (device-array-free! (cdr e)))) entries))

        ;; Starts an update: sets the learning rate, counts the step and
        ;; returns the per-step values (hyper).
        (define (begin-step! who learning-rate ema-decay)
          (when (and ema-decay (not ema-d))
            (error who "ema-decay: was given, but this training state keeps no EMA (make it with ema-decay:)"))
          (when learning-rate (set-learning-rate! optimizer learning-rate))
          (set! step (+ step 1))
          (hyper-array (get-learning-rate optimizer) (if ema-decay (exact->inexact ema-decay) ema-d)))

        ;; Takes the new parameters, state and EMA from outs, whose names
        ;; (out kind leaf) gives.  A parameter's old device array that the
        ;; call did not consume (the call bound a host array in its place)
        ;; is freed.
        (define (absorb! outs out)
          (let ((value (lambda (kind n) (cdr (assq (out kind n) outs)))))
            (set! arrays (map (lambda (a)
                                (if (assq (car a) trained)
                                    (let ((new (value "p" (car a))))
                                      (when (and (device-array-live? (cdr a)) (not (eq? new (cdr a))))
                                        (device-array-free! (cdr a)))
                                      (cons (car a) new))
                                    a))
                              arrays))
            (set! states (map (lambda (e)
                                (cons (car e) (map (lambda (s) (cons (car s) (value (state-kind (car s)) (car e))))
                                                   (cdr e))))
                              states))
            (when ema-d
              (set! emas (map (lambda (e) (cons (car e) (value "ema" (car e)))) emas)))))

        ;; Runs thunk under the fusion policy of the state's device; the
        ;; policy takes effect when the first call compiles the function.
        ;; On a device other than the host, every element-wise step fuses
        ;; into the next one, whatever host backends are registered
        ;; (fusion does not change results).  On the host a fused step
        ;; that no backend runs natively would be slower, so fusion follows
        ;; the backends: the update function (UPDATE? true) fuses every pair
        ;; some backend would run natively (policy native), and a step
        ;; function keeps the usual policy for its loss and gradients while
        ;; its update part fuses the same way (update-fusion: of
        ;; make-ssa-function, native by default).
        (define (with-device-fusion thunk #!optional (update? #f))
          (cond ((not (host-device? device)) (parameterize ((segop-fusion 'all)) (thunk)))
                ((and update? (eq? (segop-fusion) #t)) (parameterize ((segop-fusion 'native)) (thunk)))
                (else (thunk))))

        ;; The device array of state entry kind ("m", "ema", ...) of leaf.
        (define (state-array kind leaf)
          (if (equal? kind "ema")
              (cdr (assq leaf emas))
              (cdr (assq (string->symbol kind) (cdr (assq leaf states))))))

        ;; The step function of f, made once for each f.  The list is
        ;; searched by identity, as an assq over records is safe across
        ;; garbage collections.
        (define step-functions '())
        (define (step-function f)
          (or (let ((e (assq f step-functions))) (and e (cdr e)))
              (let* ((own (append-map (lambda (l)
                                        (map (lambda (k) (step-update-name k (car l))) (state-kinds form l)))
                                      (form-leaves form)))
                     (g (am-function-with-update
                         f (step-update form)
                         update-arguments: (cons (step-update-name "hyper" #f) own)
                         donate: (append (map (lambda (l) (cons (step-update-name "p" (car l)) (car l)))
                                              (form-leaves form))
                                         (map (lambda (n) (cons n n)) own)))))
                (set! step-functions (cons (cons f g) step-functions))
                g)))

        ;; The update's own arguments of a step function: the state, the
        ;; EMA and the per-step values.
        (define (step-arguments hyper)
          (cons (cons (step-update-name "hyper" #f) hyper)
                (append-map (lambda (l)
                              (map (lambda (k) (cons (step-update-name k (car l)) (state-array k (car l))))
                                   (state-kinds form l)))
                            (form-leaves form))))

        (define (place! f bindings)
          (unless (am-function? f)
            (error 'device-train-place "not a compiled function (make-am-function)" f))
          (am-function-place (step-function f)
                             (append bindings
                                     (step-arguments (device-put (hyper-array (get-learning-rate optimizer) ema-d)
                                                                 device label: "update values")))
                             device arrays: arrays))

        (define (step-call! placed fetch replace learning-rate ema-decay)
          (let ((g (am-function-placed-function placed)))
            (unless (any (lambda (e) (eq? (cdr e) g)) step-functions)
              (error 'device-train-step/async! "the bindings were not placed by device-train-place for this training state"))
            (let* ((hyper (begin-step! 'device-train-step/async! learning-rate ema-decay))
                   (norm-name (and (form-norm? form) (step-update-name "grad-norm" #f))))
              (let-values (((outs no-grads completion)
                            (with-device-fusion
                             (lambda ()
                               (am-function-call/async
                                g placed fetch: (if norm-name (cons norm-name fetch) fetch)
                                replace: (append replace arrays (step-arguments hyper)))))))
                (absorb! outs step-update-name)
                (let ((update-outs (append (if norm-name (list norm-name) '())
                                           (map (lambda (l) (step-update-name "p" (car l))) (form-leaves form))
                                           (map car (cdr (step-arguments hyper))))))
                  (values (remove (lambda (o) (memq (car o) update-outs)) outs)
                          (and norm-name (cdr (assq norm-name outs)))
                          completion))))))

        (define (update! grads learning-rate ema-decay)
          (let ((missing (filter (lambda (l) (not (assq (car l) grads))) trained)))
            (when (pair? missing)
              (error 'device-train-update!
                     (sprintf "no gradient for ~a" (string-intersperse (map (lambda (l) (symbol->string (car l))) missing) ", ")))))
          (let* ((bindings
                  (cons (cons 'hyper (begin-step! 'device-train-update! learning-rate ema-decay))
                        (append-map
                         (lambda (l)
                           (let ((n (car l)))
                             (append (list (cons (prefixed "p" n) (cdr (assq n arrays)))
                                           (cons (prefixed "g" n) (cdr (assq n grads))))
                                     (map (lambda (s) (cons (prefixed (state-kind (car s)) n) (cdr s)))
                                          (cdr (assq n states)))
                                     (if ema-d (list (cons (prefixed "ema" n) (cdr (assq n emas)))) '()))))
                         trained))))
            (let-values (((outs no-grads completion)
                          (with-device-fusion
                           (lambda () (ssa-function-call/async update-fn bindings
                                                               fetch: (if (form-norm? form) '(grad-norm) '())))
                           #t)))
              (absorb! outs (lambda (kind n) (prefixed kind n)))
              (and (form-norm? form) (cdr (assq 'grad-norm outs))))))

        (define (sync! params? optimizer?)
          (when params?
            (for-each (lambda (l) (device-get (cdr (assq (car l) arrays)) into: (tensor-data (cdr l)))) leaves))
          (when optimizer?
            (let ((buffers (optimizer-buffers optimizer)))
              (for-each (lambda (l pos)
                          (for-each (lambda (s)
                                      (device-get (cdr s) into: (alist-value (list-ref buffers pos) (car s) #f)))
                                    (cdr (assq (car l) states))))
                        trained positions)
              (load-optimizer-state! optimizer
                                     `((step . ,step) (learning-rate . ,(get-learning-rate optimizer)))
                                     buffers))))

        (put-leaves!)
        (put-states!)
        (put-emas! ema-init)

        (object
         ((device-train-state? self) #t)
         ((%device-train-update! self grads learning-rate ema-decay)
          (update! grads learning-rate ema-decay))
         ((device-train-arrays self) arrays)
         ((device-train-ema-arrays self) emas)
         ((device-train-trained-names self) (map car trained))
         ((device-train-step-count self) step)
         ((device-train-device self) device)
         ((device-train-update-function self) update-fn)
         ((device-train-place self f bindings) (place! f bindings))
         ((%device-train-step/async! self placed fetch replace learning-rate ema-decay)
          (step-call! placed fetch replace learning-rate ema-decay))
         ((%device-train-sync! self params? optimizer?) (sync! params? optimizer?))
         ((device-train-ema-get self)
          (map (lambda (e) (cons (car e) (device-get (cdr e)))) emas))
         ((%device-train-load! self ema)
          (let ((old (append arrays (append-map cdr states) emas)))
                     (for-each (lambda (e) (when (device-array-live? (cdr e)) (block-until-ready! (cdr e)))) old)
                     (let ((old-emas emas))
                       (put-leaves!)
                       (put-states!)
                       (set! step (alist-value (optimizer-update-rule optimizer) 'step 0))
                       (if ema
                           (put-emas! ema)
                           (set! emas old-emas))
                       (free-all! (filter (lambda (e) (not (memq (cdr e) (map cdr emas)))) old)))))))))

  ;;; ================================================================
  ;;; A training loop for one compiled function
  ;;; ================================================================

  (define-predicate am-device-trainer?)
  (define-operation (%am-device-trainer-step! tr batch fetch keep learning-rate))
  (define-operation (am-device-trainer-state tr))
  (define-operation (am-device-trainer-sync! tr))
  (define-operation (am-device-trainer-step-function tr))

  (define (am-device-trainer-step! tr batch #!key (fetch '()) (keep '()) (learning-rate #f))
    (%am-device-trainer-step! tr batch fetch keep learning-rate))

  (define (make-am-device-trainer f params optimizer device
                                  #!key (max-grad-norm #f) (grad-norm #f) (ema-decay #f)
                                  (learning-rate-scales '()) (fused-update #t))
    "A trainer of the compiled function F (make-am-function, with a scalar
     output and the parameters in its wrt) on DEVICE, with the parameters
     PARAMS (an association list from argument names to tensors or
     variable trees) kept in a training state there (see
     make-device-train-state for OPTIMIZER and the keys).

     (am-device-trainer-step! tr batch #!key fetch keep learning-rate)
     calls F on the state's parameters and BATCH, an association list from
     the other argument names to tensors, host arrays or device arrays,
     and updates the state with the gradients, and returns two values:
     an association list holding the scalar output and the outputs in
     FETCH as array futures and the outputs in KEEP as device arrays, and
     the gradients' global norm as an array future (#f unless
     MAX-GRAD-NORM or GRAD-NORM asks for the norm).  The step does not
     wait for the device; the other outputs and the gradients give their
     memory back for the next step.  When F is traced on its arguments
     (trace-with-arguments?), the first step with new argument shapes
     copies the parameters to their host tensors and traces on those and
     on BATCH, which must then hold host values; the later steps run on
     the device arrays.

     With FUSED-UPDATE true (the default), one call of a step function
     (device-train-place) computes the gradients and the update, and the
     gradients never leave the device.  With FUSED-UPDATE #f, the step
     calls F and then the state's update function, which takes F's
     gradients as device arrays.

     (am-device-trainer-state tr) is the training state;
     (am-device-trainer-sync! tr) copies the parameters and the optimizer
     state to the host (device-train-sync!);
     (am-device-trainer-step-function tr) is the compiled function the
     steps call (the step function, or F with FUSED-UPDATE #f), or #f
     before the first step."
    (unless (am-function? f) (error 'make-am-device-trainer "not a compiled function (make-am-function)" f))
    (let ((loss (am-function-scalar-output f)))
      (unless loss
        (error 'make-am-device-trainer "the function names no scalar output (scalar-output:) to minimize"))
      (let ((st (make-device-train-state device params optimizer max-grad-norm: max-grad-norm
                                         grad-norm: grad-norm ema-decay: ema-decay
                                         learning-rate-scales: learning-rate-scales))
            (placed #f))
        (object
         ((am-device-trainer? self) #t)
         ((am-device-trainer-state self) st)
         ((am-device-trainer-sync! self) (device-train-sync! st))
         ((am-device-trainer-step-function self) (and placed (am-function-placed-function placed)))
         ((%am-device-trainer-step! self batch fetch keep learning-rate)
             (for-each (lambda (b)
                         (when (assq (car b) params)
                           (error 'am-device-trainer-step! (sprintf "the batch binds the parameter ~a" (car b)))))
                       batch)
             (let* ((first? (not placed))
                    (_ (unless placed
                         (set! placed (if fused-update
                                          (device-train-place st f (append params batch))
                                          (am-function-place f (append params batch) device
                                                             arrays: (device-train-arrays st))))))
                    (g (am-function-placed-function placed))
                    (fetched (cons loss (delete loss fetch)))
                    (replace (append (device-train-arrays st) (if first? '() batch)))
                    ;; A function traced on its arguments traces each new
                    ;; argument shape on host arrays holding the current
                    ;; parameters.
                    (host-trace? (and (am-function-trace-with-arguments? f)
                                      (not (am-function-specialized? g placed replace: replace))))
                    (_ (when host-trace? (device-train-sync! st optimizer: #f)))
                    (keep? (lambda (o) (or (memq (car o) fetched) (memq (car o) keep))))
                    (free-rest! (lambda (outs)
                                  (for-each (lambda (o)
                                              (unless (keep? o)
                                                (when (device-array? (cdr o)) (device-array-free! (cdr o)))))
                                            outs))))
               (if fused-update
                   (let-values (((outs norm completion)
                                 (device-train-step/async!
                                  st placed fetch: fetched learning-rate: learning-rate
                                  replace: (cond (host-trace? (append (append-map am-binding-leaves params) batch))
                                                 (first? '())
                                                 (else batch)))))
                     (free-rest! outs)
                     (values (filter keep? outs) norm))
                   (let-values (((outs grads completion)
                                 (am-function-call/async f placed fetch: fetched
                                                         replace: (if host-trace?
                                                                      (append (append-map am-binding-leaves params) batch)
                                                                      replace))))
                     (let ((norm (device-train-update! st grads learning-rate: learning-rate)))
                       (for-each (lambda (g) (device-array-free! (cdr g))) grads)
                       (free-rest! outs)
                       (values (filter keep? outs) norm))))))))))

;;; ================================================================
  ;;; Rows of device arrays
  ;;; ================================================================

  (define (make-device-row-gather names #!key (name 'row-gather))
    "A procedure that selects rows of device arrays on their device.

     NAMES lists the names of the arrays, symbols.  The procedure takes
     an association list from each of NAMES to a device array, all with
     the same number of rows (extent of the first axis), and a non-empty
     list of row positions; it returns an association list from NAMES to
     new device arrays whose row k is row (list-ref rows k) of the given
     array.  A position may appear more than once.  The given arrays stay
     live, and the call does not wait for the device.  The selection runs
     as one compiled function, NAME in messages, with one specialization
     for each combination of shapes."
    (unless (and (list? names) (pair? names) (every symbol? names))
      (error 'make-device-row-gather "names must be a non-empty list of symbols" names))
    (when (memq 'row-positions names)
      (error 'make-device-row-gather "row-positions is the name of the positions argument; name the arrays otherwise"))
    (let ((f (make-ssa-function
              (lambda (args)
                (let ((rows (cdr (assq 'row-positions args))))
                  (map (lambda (n) (cons n (var-gather (cdr (assq n args)) rows))) names)))
              name: name)))
      (lambda (arrays rows)
        (for-each (lambda (n)
                    (let ((a (assq n arrays)))
                      (unless (and a (device-array? (cdr a)))
                        (error name (sprintf "no device array for ~a" n)))))
                  names)
        (unless (and (list? rows) (pair? rows) (every (lambda (r) (and (integer? r) (exact? r))) rows))
          (error name "the row positions must be a non-empty list of exact integers" rows))
        (let ((count (car (device-array-shape (cdr (assq (car names) arrays))))))
          (for-each (lambda (n)
                      (let ((k (car (device-array-shape (cdr (assq n arrays))))))
                        (unless (= k count)
                          (error name (sprintf "~a has ~a rows, but ~a has ~a" n k (car names) count)))))
                    names)
          (for-each (lambda (r)
                      (unless (< -1 r count)
                        (error name (sprintf "row position ~a is outside the ~a rows" r count))))
                    rows))
        (let-values (((outs grads completion)
                      (ssa-function-call/async
                       f (cons (cons 'row-positions (make-morphism (list->s32vector rows) (list (length rows)) 's32))
                               (map (lambda (n) (assq n arrays)) names)))))
          (map (lambda (n) (assq n outs)) names)))))

) ;; end module nanograd-device-train
