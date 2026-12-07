;;;; spec.scm - layer specifications, variable trees and bound layers
;;;
;;; A layer is described in two parts.  A spec says what the layer
;;; computes: its sizes, flags, data type, name and child specs.  A
;;; spec does not hold state data such as tensors.
;;; The variables are the tensors a spec computes with, represented
;;  as a named tree in two collections:
;;; params, the trainable tensors, and state, the tensors that are
;;; updated by the computation itself rather than by an optimizer (e.g.
;;; running statistics).
;;;
;;;   (layer-init spec)              fresh variables for SPEC
;;;   (layer-apply spec vars x)      output and new state, as two values
;;;   (bind spec vars)               a layer object with forward/parameters
;;;
;;; layer-apply does not change its arguments: it returns the new
;;; state, and a stateless spec returns the state it was given (eq?).
;;; The tensors themselves are mutable buffers;
;;; optimizers update their data in place.  One spec can therefore run
;;; on several sets of variables: live parameters, detached views of
;;; them, or a separate averaged copy.
;;;
;;; A tree is either a tensor (a leaf) or an association list of
;;; (name . tree) entries with symbol names, unique among siblings.
;;; The variables of a spec are the association list
;;;   ((params . tree) (state . tree))
;;; Each child spec contributes one subtree under its own name.
;;;
;;; A bound layer pairs a spec with variables and offers the layer
;;; protocol used throughout nanograd (forward, parameters,
;;; zero-grad-layer!, ...).  The operations of that protocol are defined
;;; here and re-exported by nanograd-layer.
;;;
;;; Checkpoints store the configuration of a spec together with its
;;; variables, keyed by path strings such as "block0/token-mix/fc1/weight",
;;; and optionally the state of an optimizer, so that training can
;;; continue from them.

(module nanograd-spec
  (
   ;; Layer protocol
   layer? forward parameters zero-grad-layer! layer-name
   set-training-mode! set-eval-mode!

   ;; Specs
   spec? spec-name spec-type
   layer-init layer-apply layer-config spec-decorate
   ->spec-name check-unique-names
   register-spec-type! config->spec config-ref

   ;; Bound layers
   bind bind-init bound-layer? layer-spec layer-vars

   ;; Variable trees
   make-vars vars? vars-params vars-state vars-map
   tree-leaf? tree-map tree-leaves tree-paths tree-ref tree-ref/default
   tree-replace-leaves tree-copy! vars-copy!
   path->string string->path
   child-vars state-update apply-child init-children

   ;; Random numbers and parameter initialization
   make-rng rng-uniform rng-integer rng-normal rng-truncated-normal
   rng-state rng-from-state
   make-filled-tensor make-sampled-tensor init-weight-tensor

   ;; Checkpoints
   vars->serializable serializable->vars load-vars!
   save-checkpoint load-checkpoint load-checkpoint-optimizer!
   read-checkpoint checkpoint-ref
   )

  (import
   scheme
   (chicken base)
   (chicken format)
   (chicken random)
   (chicken string)
   (srfi 1)
   (srfi 4)
   yasos
   (prefix random-mtzig mtzig:)
   (only cbor write-cbor-file read-cbor-file)
   nanograd-autograd
   (only nanograd-optimizer optimizer->serializable restore-optimizer!)
   )

  ;;; ==================================================================
  ;;; Layer protocol
  ;;; ==================================================================

  (define-predicate layer?)
  (define-operation (forward layer . rest))
  (define-operation (parameters layer))
  (define-operation (zero-grad-layer! layer))
  (define-operation (layer-name layer))
  (define-operation (set-training-mode! layer training?))
  (define-operation (set-eval-mode! layer))

  ;;; ==================================================================
  ;;; Spec protocol
  ;;; ==================================================================

  ;; Every spec answers spec?, spec-name (a symbol), spec-type (a
  ;; symbol naming its constructor in the configuration registry),
  ;; layer-init, layer-apply and layer-config.
  ;;
  ;;   (layer-init spec #!key rng)
  ;;   (layer-apply spec vars x #!key training? ...)
  ;;
  ;; spec-decorate is called by bind with the bound layer; a spec may
  ;; return an object that adds operations specific to its kind of
  ;; layer (for example dense-layer? or layer->serializable).  The
  ;; default returns the bound layer unchanged.

  (define-predicate spec?)
  (define-operation (spec-name spec))
  (define-operation (spec-type spec))
  (define-operation (layer-init spec . options))
  (define-operation (layer-apply spec . arguments))
  (define-operation (layer-config spec))
  (define-operation (spec-decorate spec bound) bound)

  (define (->spec-name name)
    "NAME as a symbol; strings are converted."
    (cond ((symbol? name) name)
          ((string? name) (string->symbol name))
          (else (error '->spec-name "a spec name must be a symbol or string" name))))

  (define (check-unique-names who names)
    "Signals an error from WHO when the list of symbols NAMES holds a
     name twice.  Returns NAMES."
    (let loop ((ns names))
      (cond ((null? ns) names)
            ((memq (car ns) (cdr ns))
             (error who "duplicate name among siblings" (car ns)))
            (else (loop (cdr ns))))))

  ;; Specs are rebuilt from their configuration through a registry
  ;; that maps a spec type to a procedure taking the configuration.
  ;; Each module that defines a spec registers it when loaded.

  (define spec-registry '())

  (define (register-spec-type! type make-from-config)
    "Registers MAKE-FROM-CONFIG as the procedure that rebuilds specs of
     type TYPE from their configuration."
    (set! spec-registry
      (cons (cons type make-from-config)
            (remove (lambda (entry) (eq? (car entry) type)) spec-registry))))

  (define (config-ref config key #!optional (default (void)))
    "The value stored under KEY in the configuration alist CONFIG.
     Without DEFAULT, a missing key is an error."
    (let ((entry (assq key config)))
      (cond (entry (cdr entry))
            ((eq? default (void))
             (error 'config-ref "configuration has no entry" key))
            (else default))))

  (define (config->spec config)
    "Rebuilds a spec from the configuration CONFIG, as returned by
     layer-config."
    (let* ((type (config-ref config 'type))
           (entry (assq type spec-registry)))
      (unless entry
        (error 'config->spec "no spec type registered under this name" type))
      ((cdr entry) config)))

  ;;; ==================================================================
  ;;; Variable trees
  ;;; ==================================================================

  (define (tree-leaf? x) (tensor? x))

  (define (tree-node? x)
    (and (list? x)
         (every (lambda (e) (and (pair? e) (symbol? (car e)))) x)))

  (define (tree-map f tree)
    "The tree of the same shape and names as TREE, with each leaf x
     replaced by (F x)."
    (cond ((tree-leaf? tree) (f tree))
          ((tree-node? tree)
           (map (lambda (e) (cons (car e) (tree-map f (cdr e)))) tree))
          (else (error 'tree-map "not a variable tree" tree))))

  (define (tree-paths tree)
    "The leaves of TREE in definition order, each as (path . leaf),
     where path is the list of names leading to the leaf."
    ;; The walk collects leaves in reverse order; one reverse at the
    ;; end restores definition order.
    (reverse
     (let walk ((tree tree) (prefix '()) (acc '()))
       (cond ((tree-leaf? tree) (cons (cons (reverse prefix) tree) acc))
             ((tree-node? tree)
              (fold (lambda (e acc) (walk (cdr e) (cons (car e) prefix) acc))
                    acc tree))
             (else (error 'tree-paths "not a variable tree" tree))))))

  (define (tree-leaves tree)
    "The leaves of TREE in definition order: depth first, children in
     the order they appear."
    (map cdr (tree-paths tree)))

  (define (tree-ref tree path)
    "The subtree of TREE at PATH, a list of names."
    (let loop ((t tree) (p path))
      (cond ((null? p) t)
            ((and (tree-node? t) (assq (car p) t))
             => (lambda (e) (loop (cdr e) (cdr p))))
            (else (error 'tree-ref "no such path in tree" path)))))

  (define (tree-ref/default tree path default)
    "As tree-ref, but returns DEFAULT when PATH is not in TREE."
    (let loop ((t tree) (p path))
      (cond ((null? p) t)
            ((and (tree-node? t) (assq (car p) t))
             => (lambda (e) (loop (cdr e) (cdr p))))
            (else default))))

  (define (tree-replace-leaves tree leaves)
    "The tree of the same shape and names as TREE whose leaves, in
     definition order, are the elements of the list LEAVES.  Turns a
     flat list of tensors kept in parameter order (such as an
     averaged copy of the parameters) back into a variable tree."
    (let ((rest leaves))
      (let ((result
             (tree-map (lambda (old)
                         (when (null? rest)
                           (error 'tree-replace-leaves "too few leaves"))
                         (let ((new (car rest)))
                           (set! rest (cdr rest))
                           new))
                       tree)))
        (unless (null? rest)
          (error 'tree-replace-leaves "too many leaves" (length rest)))
        result)))

  (define (path->string path)
    "The path (a b c) as the string \"a/b/c\"."
    (string-intersperse (map symbol->string path) "/"))

  (define (string->path s)
    "The string \"a/b/c\" as the path (a b c)."
    (map string->symbol (string-split s "/")))

  (define (tree-copy! dst src)
    "Copies the data of each tensor of the tree SRC into the tensor at
     the same path of the tree DST, in place, and returns DST.  The two
     trees must have the same paths, and tensors at the same path the
     same dtype and shape.  Anything holding the tensors of DST, such
     as an optimizer, sees the new values."
    (let ((dst-paths (tree-paths dst))
          (src-paths (tree-paths src)))
      (unless (equal? (map car dst-paths) (map car src-paths))
        (error 'tree-copy! "the trees have different paths"
               (map (lambda (p) (path->string (car p))) dst-paths)
               (map (lambda (p) (path->string (car p))) src-paths)))
      (for-each
       (lambda (d s)
         (let ((to (cdr d))
               (from (cdr s)))
           (unless (eq? (tensor-dtype to) (tensor-dtype from))
             (error 'tree-copy! "dtype differs at path" (path->string (car d))
                    (tensor-dtype from) (tensor-dtype to)))
           (unless (equal? (tensor-shape to) (tensor-shape from))
             (error 'tree-copy! "shape differs at path" (path->string (car d))
                    (tensor-shape from) (tensor-shape to)))
           (case (tensor-dtype to)
             ((f32) (sblit (tensor-data to) (tensor-data from)))
             ((f64) (dblit (tensor-data to) (tensor-data from)))
             (else (error 'tree-copy! "unsupported dtype" (tensor-dtype to))))))
       dst-paths src-paths)
      dst))

  ;;; Variables: the two collections of a spec.

  (define (make-vars params state)
    "Variables with trainable tensors PARAMS and other tensors STATE,
     both variable trees."
    (list (cons 'params params) (cons 'state state)))

  (define (vars? x)
    (and (list? x) (= (length x) 2)
         (pair? (car x)) (eq? (caar x) 'params)
         (pair? (cadr x)) (eq? (caadr x) 'state)))

  (define (vars-params vars) (cdr (car vars)))
  (define (vars-state vars) (cdr (cadr vars)))

  (define (vars-map f vars)
    "Applies F to every tensor of VARS, params and state alike, keeping
     names.  (vars-map detach vars) gives variables whose tensors are
     cut from the gradient graph."
    (make-vars (tree-map f (vars-params vars))
               (tree-map f (vars-state vars))))

  (define (vars-copy! dst src)
    "Copies the data of the variables SRC into the variables DST, params
     and state alike, as tree-copy! does, and returns DST."
    (tree-copy! (vars-params dst) (vars-params src))
    (tree-copy! (vars-state dst) (vars-state src))
    dst)

  ;;; Composite specs.  A composite spec stores the variables of each
  ;;; child under the child's name.  Its params tree lists every child,
  ;;; with an empty tree for a child without parameters; its state tree
  ;;; lists only children that have state.

  (define (child-vars vars name)
    "The variables of the child NAME within the variables VARS of a
     composite spec."
    (make-vars (tree-ref/default (vars-params vars) (list name) '())
               (tree-ref/default (vars-state vars) (list name) '())))

  (define (state-update state name child-state)
    "The state tree STATE with the subtree of child NAME replaced by
     CHILD-STATE.  Returns STATE itself (eq?) when the child state is
     unchanged, so stateless composites pass their state through."
    (let ((old (tree-ref/default state (list name) '())))
      (cond ((eq? old child-state) state)
            ((null? child-state)
             (remove (lambda (e) (eq? (car e) name)) state))
            ((assq name state)
             (map (lambda (e) (if (eq? (car e) name) (cons name child-state) e))
                  state))
            (else (append state (list (cons name child-state)))))))

  (define (init-children children rng)
    "Fresh variables for a composite spec with the child specs
     CHILDREN: each child's params under its name, in order, and the
     state of the children that have state."
    (check-unique-names 'init-children (map spec-name children))
    (let ((inits (map (lambda (s) (cons (spec-name s) (layer-init s rng: rng)))
                      children)))
      (make-vars (map (lambda (c) (cons (car c) (vars-params (cdr c)))) inits)
                 (filter-map (lambda (c)
                               (let ((st (vars-state (cdr c))))
                                 (and (pair? st) (cons (car c) st))))
                             inits))))

  (define (apply-child child vars state x training? . options)
    "Applies the child spec CHILD to X with its variables taken from
     the composite variables VARS.  STATE is the composite state so far.
     Returns two values: the child's output and the composite state
     with the child's new state in place."
    (let-values (((y child-state)
                  (apply layer-apply child (child-vars vars (spec-name child)) x
                         training?: training? options)))
      (values y (state-update state (spec-name child) child-state))))

  ;;; ==================================================================
  ;;; Bound layers
  ;;; ==================================================================

  (define-predicate bound-layer?)
  (define-operation (layer-spec layer))
  (define-operation (layer-vars layer))

  (define (bind spec vars)
    "A layer object that computes SPEC with the variables VARS.

     forward calls layer-apply with the layer's current mode and keeps
     the returned state for the next call; this is the only state the
     object changes.  parameters returns the leaves of the params tree
     in definition order.  Bound layers start in training mode.
     Operations the bound layer does not define (for example
     layer-input-size) are answered by the spec."
    (unless (spec? spec) (error 'bind "not a layer spec" spec))
    (unless (vars? vars) (error 'bind "not a variables tree" vars))
    (let ((params (vars-params vars))
          (state (vars-state vars))
          (training? #t))
      (spec-decorate
       spec
       (object-with-ancestors ((base spec))
         ((spec? self) #f)
         ((layer? self) #t)
         ((bound-layer? self) #t)
         ((layer-name self) (symbol->string (spec-name spec)))
         ((layer-spec self) spec)
         ((layer-vars self) (make-vars params state))
         ((forward self x . options)
          (let-values (((y new-state)
                        (apply layer-apply spec (make-vars params state) x
                               training?: training? options)))
            (set! state new-state)
            y))
         ((parameters self) (tree-leaves params))
         ((zero-grad-layer! self) (for-each zero-grad! (tree-leaves params)))
         ((set-training-mode! self mode) (set! training? mode))
         ((set-eval-mode! self) (set! training? #f))))))

  (define (bind-init spec #!key (rng #f))
    "SPEC bound to fresh variables: (bind SPEC (layer-init SPEC rng: RNG))."
    (bind spec (layer-init spec rng: rng)))

  ;;; ==================================================================
  ;;; Random numbers and initialization
  ;;; ==================================================================

  ;; A generator is a random-mtzig state (Mersenne Twister with
  ;; ziggurat normals), local to its owner.  Procedures that take a
  ;; generator also accept #f, meaning CHICKEN's global generator, so
  ;; that set-pseudo-random-seed! keeps controlling code that passes no
  ;; generator.

  (define (make-rng seed)
    "A new local random generator seeded with the integer SEED."
    (mtzig:init seed))

  ;; A generator's state is a list of SRFI-4 vectors: the Mersenne
  ;; Twister state (a u32vector) and, after the first normal draw, the
  ;; ziggurat tables (u32vectors and f64vectors).  CBOR stores these as
  ;; typed arrays, so a generator can be saved with a checkpoint.

  (define (state-vector? v)
    (or (u32vector? v) (f64vector? v)))

  (define (copy-state-vector v)
    (if (u32vector? v)
        (let* ((n (u32vector-length v))
               (w (make-u32vector n)))
          (do ((i 0 (+ i 1))) ((= i n) w)
            (u32vector-set! w i (u32vector-ref v i))))
        (dcopy v)))

  (define (rng-state rng)
    "A copy of the state of the local generator RNG, as data that can
     be written as CBOR.  Drawing from RNG afterwards does not change
     the copy."
    (unless (and (pair? rng) (list? rng) (every state-vector? rng))
      (error 'rng-state "not a local random generator" rng))
    (map copy-state-vector rng))

  (define (rng-from-state state)
    "A new local generator in the state STATE, as returned by
     rng-state.  It draws the same numbers that the original generator
     drew after its state was taken."
    (unless (and (pair? state) (list? state) (u32vector? (car state))
                 (every state-vector? state))
      (error 'rng-from-state "not a random generator state" state))
    (map copy-state-vector state))

  (define (rng-uniform rng)
    "A uniform real in [0, 1) from RNG, or from the global generator
     when RNG is #f."
    (if rng (mtzig:randu! rng) (pseudo-random-real)))

  (define (rng-integer rng n)
    "A uniform integer in [0, N) from RNG, or from the global generator
     when RNG is #f.  N is a positive integer."
    (if rng
        (min (- n 1) (inexact->exact (floor (* n (mtzig:randu! rng)))))
        (pseudo-random-integer n)))

  (define (rng-normal rng)
    "A standard normal real from RNG, or from the global generator
     (Box-Muller) when RNG is #f."
    (if rng
        (mtzig:randn! rng)
        (let loop ()
          (let ((u1 (pseudo-random-real)))
            (if (<= u1 0.0)
                (loop)
                (* (sqrt (* -2.0 (log u1)))
                   (cos (* 2.0 3.141592653589793 (pseudo-random-real)))))))))

  (define (rng-truncated-normal rng bound)
    "A standard normal real conditioned on |z| <= BOUND, by rejection."
    (let loop ()
      (let ((z (rng-normal rng)))
        (if (<= (abs z) bound) z (loop)))))

  (define (make-dtype-vector dtype n value)
    (case dtype
      ((f32) (make-f32vector n value))
      ((f64) (make-f64vector n value))
      (else (error 'make-dtype-vector "unsupported dtype" dtype))))

  (define (make-filled-tensor shape value dtype #!key (requires-grad? #t))
    "A tensor of SHAPE and DTYPE with every element VALUE."
    (make-base-tensor (make-dtype-vector dtype (apply * shape) (exact->inexact value))
                      shape dtype requires-grad?))

  (define (make-sampled-tensor shape dtype sample #!key (requires-grad? #t))
    "A tensor of SHAPE and DTYPE whose elements, in row-major order,
     are successive results of the procedure SAMPLE, called with no
     arguments."
    (let* ((n (apply * shape))
           (data (make-dtype-vector dtype n 0.0)))
      (case dtype
        ((f32) (do ((i 0 (+ i 1))) ((= i n)) (f32vector-set! data i (sample))))
        ((f64) (do ((i 0 (+ i 1))) ((= i n)) (f64vector-set! data i (sample)))))
      (make-base-tensor data shape dtype requires-grad?)))

  (define (init-weight-tensor shape dtype init fan-in rng)
    "A trainable weight tensor of SHAPE initialized by the scheme INIT:
       'uniform       sqrt(2 / fan-in) * (u - 1/2), u uniform in [0, 1)
       'lecun-normal  normal with standard deviation 1/sqrt(fan-in),
                      truncated at two standard deviations
       'zeros         every element 0; draws no random numbers
     RNG is a generator from make-rng, or #f for the global generator."
    (case init
      ((zeros) (make-filled-tensor shape 0.0 dtype))
      ((uniform)
       (let ((a (sqrt (/ 2.0 fan-in))))
         (make-sampled-tensor shape dtype
                              (lambda () (* a (- (rng-uniform rng) 0.5))))))
      ((lecun-normal)
       (let ((s (/ 1.0 (sqrt fan-in))))
         (make-sampled-tensor shape dtype
                              (lambda () (* s (rng-truncated-normal rng 2.0))))))
      (else (error 'init-weight-tensor "unknown initialization scheme" init))))

  ;;; ==================================================================
  ;;; Checkpoints
  ;;; ==================================================================

  ;; In a checkpoint, each collection of variables is an association
  ;; list from path strings to tensor records ((dtype . d) (shape . s)
  ;; (data . v)), in definition order.

  (define (tensor->record t)
    `((dtype . ,(tensor-dtype t))
      (shape . ,(tensor-shape t))
      (data . ,(tensor-data t))))

  (define (tree->records tree)
    (map (lambda (p) (cons (path->string (car p)) (tensor->record (cdr p))))
         (tree-paths tree)))

  (define (vars->serializable vars)
    "The variables VARS as an association list that can be written as
     CBOR: (params . records) and (state . records), each mapping path
     strings to tensor records."
    `((params . ,(tree->records (vars-params vars)))
      (state . ,(tree->records (vars-state vars)))))

  (define (records->tree who records template)
    ;; Rebuilds a tree shaped like TEMPLATE from RECORDS, checking that
    ;; the paths agree and that each tensor has the template's dtype and
    ;; shape.  New tensors keep the template leaves' requires-grad flag.
    (let ((paths (tree-paths template)))
      (unless (= (length records) (length paths))
        (error who "checkpoint and spec differ in number of tensors"
               (length records) (length paths)))
      (tree-replace-leaves
       template
       (map (lambda (p)
              (let* ((key (path->string (car p)))
                     (leaf (cdr p))
                     (entry (assoc key records)))
                (unless entry
                  (error who "checkpoint has no tensor at path" key))
                (let ((dtype (cdr (assq 'dtype (cdr entry))))
                      (shape (cdr (assq 'shape (cdr entry))))
                      (data (cdr (assq 'data (cdr entry)))))
                  (unless (eq? dtype (tensor-dtype leaf))
                    (error who "dtype differs at path" key dtype (tensor-dtype leaf)))
                  (unless (equal? shape (tensor-shape leaf))
                    (error who "shape differs at path" key shape (tensor-shape leaf)))
                  (make-base-tensor data shape dtype (tensor-requires-grad? leaf)))))
            paths))))

  (define (serializable->vars ser template)
    "Variables from SER, as produced by vars->serializable, shaped like
     TEMPLATE: either a spec, whose (layer-init TEMPLATE) gives the
     expected variables, or a variables tree itself.  The paths, dtypes
     and shapes must match those of the template; the new tensors keep
     the template's requires-grad flags."
    (let ((template (if (vars? template) template (layer-init template))))
      (make-vars (records->tree 'serializable->vars
                                (cdr (assq 'params ser)) (vars-params template))
                 (records->tree 'serializable->vars
                                (cdr (assq 'state ser)) (vars-state template)))))

  (define (load-vars! vars ser)
    "Copies the variables in SER, as produced by vars->serializable,
     into the existing variables VARS in place and returns VARS.  The
     paths, dtypes and shapes must match.  Use this rather than
     serializable->vars when other objects, such as an optimizer or an
     averaged copy of the parameters, already hold the tensors of VARS."
    (vars-copy! vars (serializable->vars ser vars)))

  ;;; A checkpoint file holds one CBOR association list whose format
  ;;; and version entries say what wrote it.  read-checkpoint checks
  ;;; them, so that checkpoint formats built on this one (for a model
  ;;; with its own training state) can share the reading code.

  (define spec-checkpoint-format 'nanograd-spec-checkpoint)
  (define spec-checkpoint-version 1)

  (define (checkpoint-ref ckpt key #!optional (default #f))
    "The value stored under KEY in the checkpoint CKPT, as returned by
     read-checkpoint, or DEFAULT when there is none."
    (let ((entry (and (list? ckpt) (every pair? ckpt) (assq key ckpt))))
      (if entry (cdr entry) default)))

  (define (read-checkpoint filepath #!key
                           (format spec-checkpoint-format)
                           (version spec-checkpoint-version))
    "Reads the checkpoint in FILEPATH and returns its contents, an
     association list.  Its format entry must be the symbol FORMAT, and
     its version entry an integer from 1 to VERSION."
    (let ((ckpt (read-cbor-file filepath)))
      (unless (eq? (checkpoint-ref ckpt 'format) format)
        (error 'read-checkpoint "not a checkpoint of this format" filepath format))
      (let ((v (checkpoint-ref ckpt 'version)))
        (unless (and (fixnum? v) (<= 1 v version))
          (error 'read-checkpoint "unsupported checkpoint version" filepath v)))
      ckpt))

  (define (save-checkpoint filepath spec vars #!key (optimizer #f) (extra '()))
    "Writes SPEC's configuration and the variables VARS to FILEPATH as
     one CBOR data item.  With OPTIMIZER, the optimizer's state is
     written as well, so that training can continue from the file.
     EXTRA is any further CBOR-serializable data to keep with them (for
     example a step count or a random generator state from rng-state)."
    (write-cbor-file filepath
                     `((format . ,spec-checkpoint-format)
                       (version . ,spec-checkpoint-version)
                       (config . ,(layer-config spec))
                       (variables . ,(vars->serializable vars))
                       (optimizer . ,(and optimizer (optimizer->serializable optimizer)))
                       (extra . ,extra))))

  (define (checkpoint-source who source)
    ;; SOURCE is a file name or a checkpoint already read.
    (cond ((string? source) (read-checkpoint source))
          ((checkpoint-ref source 'format) source)
          (else (error who "not a checkpoint or file name" source))))

  (define (load-checkpoint source)
    "Reads a checkpoint written by save-checkpoint from SOURCE, a file
     name or the result of read-checkpoint.  Returns three values: the
     rebuilt spec, its variables and the extra data.  The spec types
     in the checkpoint must be registered, which happens when the
     modules defining them are loaded."
    (let* ((ckpt (checkpoint-source 'load-checkpoint source))
           (spec (config->spec (checkpoint-ref ckpt 'config))))
      (values spec
              (serializable->vars (checkpoint-ref ckpt 'variables) spec)
              (or (checkpoint-ref ckpt 'extra) '()))))

  (define (load-checkpoint-optimizer! source opt)
    "Restores the optimizer OPT from the optimizer state saved in the
     checkpoint SOURCE, a file name or the result of read-checkpoint.
     OPT must be of the same kind as the saved optimizer and be built
     over the loaded parameters, in the order of tree-leaves of their
     params tree.  Returns OPT."
    (let* ((ckpt (checkpoint-source 'load-checkpoint-optimizer! source))
           (saved (checkpoint-ref ckpt 'optimizer)))
      (unless saved
        (error 'load-checkpoint-optimizer! "the checkpoint holds no optimizer state"))
      (restore-optimizer! opt saved)
      opt))

) ;; end module
