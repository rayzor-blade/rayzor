//! Program-wide index of *declared* method signatures, keyed by class.
//!
//! Files TAST-lower in dependency/convergence order, so a call site can
//! reference `C.m(...)` (or `c.m(...)`) before `C`'s file has lowered — the
//! pre-registered method symbol exists but carries no type, and the call
//! result decays to an untyped Dynamic chain (whose member dispatch then
//! guesses). This index retains every parsed class/abstract's static AND
//! instance signatures (raw AST `Type` hints) so the lowering can type such a
//! symbol from its declaration on demand — fully general, no per-method pins.
//!
//! Populated in `CompilationUnit::parse_file` (the canonical, preprocessed
//! parse), and lazily by `resolve` parsing a not-yet-seen declaring file via
//! the same preprocessor config.

use parser::preprocessor::PreprocessorConfig;
use std::collections::{BTreeMap, BTreeSet};

/// Declared signature of one method (raw AST type hints; `None` where the
/// declaration omitted an annotation).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StaticMethodSig {
    pub package: Vec<String>,
    pub params: Vec<Option<parser::Type>>,
    pub param_names: Vec<String>,
    pub return_type: Option<parser::Type>,
    /// A declaration with a definition: an `extern` method has none, and a
    /// forward reference to it would never bind.
    pub has_body: bool,
    /// Compile-time methods have no runtime extension target.
    pub is_macro: bool,
    /// Each parameter's type as a bare name (`Int`, `Bool`, `String`): the
    /// annotation's, else the default value's literal kind, else None.
    pub param_kinds: Vec<Option<String>>,
    /// The method's own type parameters, in scope for `params`/`return_type`.
    pub type_params: Vec<parser::TypeParam>,
    /// Each parameter is optional (`?x`) or has a default.
    pub optional: Vec<bool>,
    /// Each parameter is a plain Int with a non-null default, which a body
    /// takes as a `NullInt` and defaults itself (MIR's
    /// `param_defaults_in_callee`).
    pub defaulted_ints: Vec<bool>,
    /// Each parameter's default when it is a literal (`1.0`, `-2`, `true`, `"a"`).
    pub default_literals: Vec<Option<parser::ExprKind>>,
}

impl StaticMethodSig {
    /// Expression wrappers describe the macro transport, not the generated value.
    pub(crate) fn runtime_hint<'a>(&self, hint: &'a parser::Type) -> Option<&'a parser::Type> {
        if self.is_macro
            && let parser::Type::Path { path, params, .. } = hint
        {
            let macro_type = path.package.is_empty()
                || path.package == ["haxe", "macro"]
                || path.package == ["haxe", "macro", "Expr"];
            let name = path.sub.as_deref().unwrap_or(&path.name);
            if macro_type {
                if name == "ExprOf" && params.len() == 1 {
                    return params.first();
                }
                if name == "Expr" && params.is_empty() {
                    return None;
                }
            }
        }
        Some(hint)
    }
}

#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct ClassSigs {
    statics: BTreeMap<String, StaticMethodSig>,
    instances: BTreeMap<String, StaticMethodSig>,
    /// Binary operator overloads: method name, static, commutative.
    operators: BTreeMap<String, Vec<(String, bool, bool)>>,
    /// Declared non-static `var`/`final`/`property` count — the object's
    /// OWN field-slot count. Inherited slots are added by walking `extends`;
    /// see `instance_field_count`.
    instance_field_count: usize,
    /// Parent class name from `extends`, exactly as written. Needed because a
    /// subclass's object layout is parent slots followed by own slots.
    extends: Option<String>,
    /// The superclass type retains generic arguments for restored declarations.
    extends_type: Option<parser::Type>,
    /// Package that declared this class, used to qualify a bare `extends`.
    package: String,
    /// Instance methods this class declares with `override`.
    overrides: BTreeSet<String>,
    /// Bodyless instance methods of an `abstract class`: virtual whether or
    /// not an implementation says `override`.
    abstracts: BTreeSet<String>,
    /// Parameter count of a body-ful `function new` this class declares itself,
    /// recorded only for a non-`extern` `class`. Every other shape (abstract,
    /// extern, bodyless `new`, inherited ctor) is absent, because a `<C>.new`
    /// stub for those would dangle and SIGILL at the call.
    ctor_params: Option<usize>,
    /// Has an instance field initialiser: without a `new` of its own, the
    /// class still gets one, taking its inherited constructor's parameters.
    instance_inits: bool,
    /// Each instance field whose initialiser is a literal, null included.
    field_literals: BTreeMap<String, parser::ExprKind>,
    /// Declared `@:structInit`: a structure literal builds an instance.
    struct_init: bool,
    /// That constructor's parameter names and literal defaults.
    ctor_signature: Option<(Vec<String>, Vec<Option<parser::ExprKind>>)>,
    /// Declares `new` in any form, or has a build macro that may add one.
    may_declare_new: bool,
    /// Interface slots: inherited declarations first, then own methods and accessors.
    interface: Option<(Vec<String>, Vec<String>)>,
    /// Interfaces named by a class's `implements` clauses.
    implements: Vec<String>,
    /// None without metadata, an empty list forwards every static member.
    forward_statics: Option<Vec<String>>,
    forward_instances: Option<Vec<String>>,
    /// Declared parameters of an abstract that forwards its constructor.
    forward_constructor: Option<Vec<String>>,
    /// Types named by `@:using(..)`, as written.
    usings: Vec<String>,
}

impl ClassSigs {
    fn table(&self, is_static: bool) -> &BTreeMap<String, StaticMethodSig> {
        if is_static {
            &self.statics
        } else {
            &self.instances
        }
    }
}

#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct StaticSigIndex {
    /// Preprocessor defines matching `CompilationUnit::parse_file`, so
    /// on-demand parses see the same `#if` branches.
    pub preprocessor: PreprocessorConfig,
    pub(crate) stdlib_preprocessor: PreprocessorConfig,
    pub(crate) stdlib_paths: Vec<std::path::PathBuf>,
    /// Qualified class name → its static signatures.
    classes: BTreeMap<String, ClassSigs>,
    /// Bare class name → all qualified names that declare it.
    bare_to_qualified: BTreeMap<String, BTreeSet<String>>,
    /// Typedef alias (`haxe.io.Bytes`) → target path (`rayzor.Bytes`).
    aliases: BTreeMap<String, String>,
    type_sources: BTreeMap<String, TypeSourceSig>,
    declaration_modules: BTreeMap<String, (Vec<String>, String)>,
    /// Files already indexed (canonical path string) — parse each once.
    indexed_files: BTreeSet<String>,
    /// Qualified names whose on-demand parse failed — don't retry.
    parse_misses: BTreeSet<String>,
    /// Type name → declaring file, recorded by the import loader from paths it
    /// already resolved, so MIR lowering (which has no resolver) can read the
    /// declaration of a class whose file lowers later. Free to record; nothing
    /// is parsed until a `new` needs it. Membership also scopes the constructor
    /// query to this program's own import graph.
    known_files: BTreeMap<String, std::path::PathBuf>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct TypeSourceSig {
    pub package: Vec<String>,
    pub imports: Vec<parser::Import>,
    pub params: Vec<parser::TypeParam>,
    pub target: Option<parser::Type>,
    pub alias: bool,
}

impl StaticSigIndex {
    /// Applies `text` and `path` to every file name this index holds.
    pub(crate) fn relocate(
        &mut self,
        text: &dyn Fn(&mut String),
        path: &dyn Fn(&mut std::path::PathBuf),
    ) {
        self.stdlib_paths.iter_mut().for_each(&path);
        self.known_files.values_mut().for_each(&path);
        self.indexed_files = std::mem::take(&mut self.indexed_files)
            .into_iter()
            .map(|mut name| {
                text(&mut name);
                name
            })
            .collect();
    }
}

impl StaticSigIndex {
    pub(crate) fn declaration_module(
        &mut self,
        name: &str,
        resolve_file: &dyn Fn(&str) -> Option<std::path::PathBuf>,
    ) -> Option<(Vec<String>, String)> {
        self.ensure_indexed(name, resolve_file);
        self.declaration_modules.get(name).cloned()
    }

    pub(crate) fn type_source(
        &mut self,
        name: &str,
        resolve_file: &dyn Fn(&str) -> Option<std::path::PathBuf>,
    ) -> Option<TypeSourceSig> {
        self.ensure_indexed(name, resolve_file);
        self.type_sources.get(name).cloned()
    }

    /// Record where a type is declared, WITHOUT parsing it: one key and one
    /// path per import the loader has already resolved. First writer wins, so
    /// a bare name two packages both spell keeps the resolution the loader
    /// made.
    pub fn record_file(&mut self, name: &str, path: std::path::PathBuf) {
        if name.is_empty() {
            return;
        }
        self.known_files.entry(name.to_string()).or_insert(path);
    }

    /// Index the file declaring `class_name` via the loader's name→path table.
    /// Separate from `ensure_indexed`, which ast_lowering reaches with a real
    /// resolver — widening it there would retype method signatures frontend-wide.
    /// No-op once the name is known, known-missing, or absent from the table.
    pub fn ensure_indexed_from_known_files(&mut self, class_name: &str) {
        if self.classes.contains_key(class_name)
            || self.aliases.contains_key(class_name)
            || self.parse_misses.contains(class_name)
        {
            return;
        }
        // Cloned out first: nothing may borrow `self` across `ensure_indexed`,
        // which takes `&mut self`. The explicit `&dyn Fn` annotation forces the
        // higher-ranked closure signature at the coercion site.
        let Some(path) = self.known_file(class_name) else {
            return;
        };
        let resolve_file: &dyn Fn(&str) -> Option<std::path::PathBuf> =
            &move |_: &str| Some(path.clone());
        self.ensure_indexed(class_name, resolve_file);
    }

    /// The file the loader resolved for `class_name`, under the name it used:
    /// the qualified name, or the bare name when the path itself spells the
    /// package (`haxe/iterators/StringIterator.hx` for
    /// `haxe.iterators.StringIterator`). Never a bare name alone.
    fn known_file(&self, class_name: &str) -> Option<std::path::PathBuf> {
        if let Some(p) = self.known_files.get(class_name) {
            return Some(p.clone());
        }
        let (_, bare) = class_name.rsplit_once('.')?;
        let p = self.known_files.get(bare)?;
        let suffix = format!("{}.hx", class_name.replace('.', "/"));
        p.ends_with(std::path::Path::new(&suffix))
            .then(|| p.clone())
    }

    /// Declared constructor arity for a class indexed under EXACTLY this name.
    /// Strict on two axes, because the caller turns a `Some` into an allocation
    /// plus a named call that must resolve: exact name (no alias or bare-name
    /// matching), and the loader must have resolved it to a file of its own.
    /// `extern class String` records no arity, so it keeps the value wrap.
    pub fn declared_constructor_arity(&mut self, class_name: &str) -> Option<usize> {
        // A module's secondary type has no file of its own but is indexed
        // with the module that declares it.
        if self.known_file(class_name).is_some() {
            self.ensure_indexed_from_known_files(class_name);
        }
        self.classes.get(class_name)?.ctor_params
    }

    /// Whether the class indexed under `class_name` is `@:structInit`.
    pub fn is_struct_init(&mut self, class_name: &str) -> bool {
        if self.known_file(class_name).is_some() {
            self.ensure_indexed_from_known_files(class_name);
        }
        self.classes.get(class_name).is_some_and(|c| c.struct_init)
    }

    /// Parameter names and literal defaults of the constructor counted by
    /// `declared_constructor_arity`.
    pub fn constructor_parameters(
        &mut self,
        class_name: &str,
    ) -> Option<(Vec<String>, Vec<Option<parser::ExprKind>>)> {
        self.declared_constructor_arity(class_name)?;
        self.classes.get(class_name)?.ctor_signature.clone()
    }

    /// The initialiser of an instance field `class_name` declares itself, when
    /// it is a literal.
    pub fn field_literal(&mut self, class_name: &str, field: &str) -> Option<parser::ExprKind> {
        self.ensure_indexed_from_known_files(class_name);
        self.classes
            .get(class_name)?
            .field_literals
            .get(field)
            .cloned()
    }

    /// The class `class_name` extends, under the name this index records it.
    pub fn parent_of(&mut self, class_name: &str) -> Option<String> {
        if self.known_file(class_name).is_some() {
            self.ensure_indexed_from_known_files(class_name);
        }
        let class = self.classes.get(class_name)?;
        let (parent, pkg) = (class.extends.clone()?, class.package.clone());
        Some(self.qualify_parent(parent, &pkg))
    }

    pub fn superclass_type_of(&mut self, class_name: &str) -> Option<parser::Type> {
        if self.known_file(class_name).is_some() {
            self.ensure_indexed_from_known_files(class_name);
        }
        self.classes.get(class_name)?.extends_type.clone()
    }

    /// Direct implemented or extended interfaces, qualified in the declaring package.
    pub fn interfaces_of(&mut self, name: &str) -> Vec<String> {
        self.ensure_indexed_from_known_files(name);
        let Some(class) = self.classes.get(name) else {
            return Vec::new();
        };
        let parents = class
            .interface
            .as_ref()
            .map(|(parents, _)| parents.clone())
            .unwrap_or_else(|| class.implements.clone());
        let package = class.package.clone();
        parents
            .into_iter()
            .map(|parent| self.qualify_parent(parent, &package))
            .collect()
    }

    /// The types a declaration's `@:using(..)` names, qualified like a parent.
    pub fn usings_of(&mut self, name: &str) -> Vec<String> {
        self.ensure_indexed_from_known_files(name);
        let Some(class) = self.classes.get(name) else {
            return Vec::new();
        };
        let package = class.package.clone();
        class
            .usings
            .clone()
            .into_iter()
            .map(|using| self.qualify_parent(using, &package))
            .collect()
    }

    pub fn forwards_static(&mut self, name: &str, member: &str) -> bool {
        self.ensure_indexed_from_known_files(name);
        self.classes
            .get(name)
            .and_then(|class| class.forward_statics.as_ref())
            .is_some_and(|names| names.is_empty() || names.iter().any(|name| name == member))
    }

    pub fn forwards_instance(&mut self, name: &str, member: &str) -> bool {
        self.ensure_indexed_from_known_files(name);
        self.classes
            .get(name)
            .and_then(|class| class.forward_instances.as_ref())
            .is_some_and(|names| names.is_empty() || names.iter().any(|name| name == member))
    }

    pub fn forwarding_constructor_params(&mut self, name: &str) -> Option<Vec<String>> {
        self.ensure_indexed_from_known_files(name);
        self.classes.get(name)?.forward_constructor.clone()
    }

    /// Whether any indexed class below `class_name` (qualified, or bare when
    /// the index knows it by that spelling) overrides `method`. A module
    /// lowered before its subclasses learns here which of its methods need a
    /// vtable slot; a subclass in an unindexed file is not seen.
    pub fn is_overridden_below(&mut self, class_name: &str, method: &str) -> bool {
        let bare = class_name.rsplit('.').next().unwrap_or(class_name);
        let subclasses: Vec<(String, String, String)> = self
            .classes
            .iter()
            .filter(|(_, c)| c.overrides.contains(method))
            .filter_map(|(qn, c)| {
                c.extends
                    .clone()
                    .map(|parent| (qn.clone(), parent, c.package.clone()))
            })
            .collect();
        for (_, parent, pkg) in subclasses {
            let mut next = Some(self.qualify_parent(parent, &pkg));
            for _ in 0..16 {
                let Some(cur) = next.take() else { break };
                if cur == class_name || cur == bare || cur.rsplit('.').next() == Some(bare) {
                    return true;
                }
                next = self.parent_of(&cur);
            }
        }
        false
    }

    /// Whether the index holds `class_name` with any instance method.
    pub fn declares_any_instance_method(&mut self, class_name: &str) -> bool {
        if self.known_file(class_name).is_some() {
            self.ensure_indexed_from_known_files(class_name);
        }
        self.classes
            .get(class_name)
            .is_some_and(|c| !c.instances.is_empty())
    }

    /// The instance methods of `class_name` that are abstract or that some
    /// indexed subclass overrides, in name order: the class's own virtual slots, as every
    /// module computes them.
    pub fn virtual_methods_of(&mut self, class_name: &str) -> Vec<String> {
        if self.known_file(class_name).is_some() {
            self.ensure_indexed_from_known_files(class_name);
        }
        let Some(class) = self.classes.get(class_name) else {
            return Vec::new();
        };
        let abstracts = class.abstracts.clone();
        let names: Vec<String> = class.instances.keys().cloned().collect();
        names
            .into_iter()
            .filter(|m| abstracts.contains(m) || self.is_overridden_below(class_name, m))
            .collect()
    }

    /// Interface layout before the declaring module has lowered, including
    /// interfaces reached through a circular import.
    pub fn interface_methods_of(&mut self, name: &str) -> Option<Vec<String>> {
        self.interface_methods_inner(name, &mut BTreeSet::new())
    }

    fn interface_methods_inner(
        &mut self,
        name: &str,
        visiting: &mut BTreeSet<String>,
    ) -> Option<Vec<String>> {
        self.ensure_indexed_from_known_files(name);
        if !visiting.insert(name.to_owned()) {
            return None;
        }
        let class = self.classes.get(name)?;
        let (parents, own) = class.interface.clone()?;
        let package = class.package.clone();
        let mut names = Vec::new();
        for parent in parents {
            let parent = self.qualify_parent(parent, &package);
            for method in self.interface_methods_inner(&parent, visiting)? {
                if !names.contains(&method) {
                    names.push(method);
                }
            }
        }
        for method in own {
            if !names.contains(&method) {
                names.push(method);
            }
        }
        visiting.remove(name);
        Some(names)
    }

    /// The parameters of an interface method as bare type names, as its
    /// slot takes them (see `indexed_static_param_kinds`), from the first
    /// interface on the `extends` chain that declares it.
    pub fn interface_param_kinds(
        &mut self,
        name: &str,
        method: &str,
    ) -> Option<Vec<Option<String>>> {
        self.interface_param_kinds_inner(name, method, &mut BTreeSet::new())
    }

    fn interface_param_kinds_inner(
        &mut self,
        name: &str,
        method: &str,
        visiting: &mut BTreeSet<String>,
    ) -> Option<Vec<Option<String>>> {
        self.ensure_indexed_from_known_files(name);
        if !visiting.insert(name.to_owned()) {
            return None;
        }
        let class = self.classes.get(name)?;
        if let Some(sig) = class.instances.get(method) {
            return Some(Self::slot_kinds(sig));
        }
        let (parents, _) = class.interface.clone()?;
        let package = class.package.clone();
        parents.into_iter().find_map(|parent| {
            let parent = self.qualify_parent(parent, &package);
            self.interface_param_kinds_inner(&parent, method, visiting)
        })
    }

    /// A bare `extends Base` names a type in the subclass's own package, then
    /// in each enclosing one; fall back to the name as written so an imported
    /// parent still resolves through the unambiguous bare form.
    fn qualify_parent(&self, parent: String, pkg: &str) -> String {
        if parent.contains('.') {
            return parent;
        }
        let segments: Vec<&str> = if pkg.is_empty() {
            Vec::new()
        } else {
            pkg.split('.').collect()
        };
        (1..=segments.len())
            .rev()
            .map(|depth| format!("{}.{}", segments[..depth].join("."), parent))
            .find(|qualified| self.classes.contains_key(qualified))
            .or_else(|| self.classes.contains_key(&parent).then(|| parent.clone()))
            // An imported parent: the one indexed type with that bare name.
            .or_else(|| match self.bare_to_qualified.get(&parent) {
                Some(names) if names.len() == 1 => names.first().cloned(),
                _ => None,
            })
            .unwrap_or(parent)
    }

    /// The ancestor whose constructor `class_name` runs, with its arity.
    ///
    /// `class Sub extends Base {}` is constructible in Haxe and runs Base's
    /// constructor. The MIR walk for that reads the current module's HIR, so a
    /// subclass whose parent was declared elsewhere finds nothing and the call
    /// goes to a stub named after a constructor that does not exist. Names are
    /// what cross a module boundary, so walk the recorded `extends` here.
    pub fn constructor_owner(&mut self, class_name: &str) -> Option<(String, usize)> {
        let mut next = Some(class_name.to_string());
        let mut seen: BTreeSet<String> = BTreeSet::new();
        // The nearest class with field initialisers owns a synthesised `new`
        // of the arity it inherits.
        let mut synthesised: Option<String> = None;
        while let Some(name) = next {
            if !seen.insert(name.clone()) {
                break; // cyclic `extends` -- stop rather than spin
            }
            // The entry file is parsed but not registered as a known file, so
            // an already-indexed class counts even without one.
            if self.known_file(&name).is_some() {
                self.ensure_indexed_from_known_files(&name);
            }
            let class = self.classes.get(&name)?;
            if let Some(arity) = class.ctor_params {
                return Some((synthesised.unwrap_or(name), arity));
            }
            if class.instance_inits && synthesised.is_none() {
                synthesised = Some(name.clone());
            }
            let (parent, pkg) = (class.extends.clone(), class.package.clone());
            next = parent.map(|p| self.qualify_parent(p, &pkg));
        }
        synthesised.map(|name| (name, 0))
    }

    /// Whether `class_name` and every class it extends are indexed and none
    /// of them can have a constructor. Unknown links answer false.
    pub fn lacks_constructor(&mut self, class_name: &str) -> bool {
        let mut next = Some(class_name.to_string());
        let mut seen: BTreeSet<String> = BTreeSet::new();
        while let Some(name) = next {
            if !seen.insert(name.clone()) {
                return false;
            }
            if self.known_file(&name).is_some() {
                self.ensure_indexed_from_known_files(&name);
            }
            let Some(class) = self.classes.get(&name) else {
                return false;
            };
            if class.may_declare_new {
                return false;
            }
            let (parent, pkg) = (class.extends.clone(), class.package.clone());
            next = parent.map(|p| self.qualify_parent(p, &pkg));
        }
        true
    }

    /// Whether the class indexed under EXACTLY this name declares instance
    /// method `name` itself. Same strictness as `declared_constructor_arity`.
    pub fn declares_instance_method(&mut self, class_name: &str, name: &str) -> bool {
        if self.known_file(class_name).is_none() {
            return false;
        }
        self.ensure_indexed_from_known_files(class_name);
        self.classes
            .get(class_name)
            .is_some_and(|c| c.instances.contains_key(name))
    }

    /// The already-indexed class declaring `method` as a static, by qualified
    /// name: `class_name` through typedef aliases, or a bare name exactly one
    /// indexed class spells. Reads only; nothing is parsed or recorded missing.
    pub fn indexed_static_owner(&self, class_name: &str, method: &str) -> Option<&str> {
        let mut name = class_name;
        for _ in 0..4 {
            if let Some((key, c)) = self.classes.get_key_value(name) {
                return c.statics.contains_key(method).then_some(key.as_str());
            }
            match self.aliases.get(name) {
                Some(target) => name = target,
                None => break,
            }
        }
        if class_name.contains('.') {
            return None;
        }
        let mut declaring = self.bare_to_qualified.get(class_name)?.iter().filter(|q| {
            self.classes
                .get(*q)
                .is_some_and(|c| c.statics.contains_key(method))
        });
        let only = declaring.next()?;
        declaring.next().is_none().then_some(only.as_str())
    }

    /// Whether an already-indexed class declares `method` as a static.
    pub fn indexed_declares_static(&self, class_name: &str, method: &str) -> bool {
        self.indexed_static_owner(class_name, method).is_some()
    }

    pub(crate) fn binary_operator_methods(
        &mut self,
        owner: &str,
        operator: super::node::BinaryOperator,
    ) -> Vec<(String, bool, bool)> {
        self.operator_methods(owner, &format!("{operator:?}"))
    }

    /// `@:op` methods by key: a binary operator's name, or `Unary<op>` for
    /// a unary one (`UnaryPostNot`).
    pub(crate) fn operator_methods(&mut self, owner: &str, key: &str) -> Vec<(String, bool, bool)> {
        self.ensure_indexed_from_known_files(owner);
        let class = self.classes.get(owner).or_else(|| {
            let names = self.bare_to_qualified.get(owner)?;
            if names.len() != 1 {
                return None;
            }
            self.classes.get(names.first()?)
        });
        class
            .and_then(|c| c.operators.get(key))
            .cloned()
            .unwrap_or_default()
    }

    /// The declared signature of `owner`'s instance method `method`.
    pub(crate) fn instance_method_sig(
        &mut self,
        owner: &str,
        method: &str,
    ) -> Option<StaticMethodSig> {
        self.ensure_indexed_from_known_files(owner);
        let class = self.classes.get(owner).or_else(|| {
            let names = self.bare_to_qualified.get(owner)?;
            self.classes.get(names.first()?)
        })?;
        class.instances.get(method).cloned()
    }

    /// The signatures of `owner`'s `@:op` methods under `key`.
    pub(crate) fn operator_signatures(&mut self, owner: &str, key: &str) -> Vec<StaticMethodSig> {
        let methods = self.operator_methods(owner, key);
        let class = self.classes.get(owner).or_else(|| {
            let names = self.bare_to_qualified.get(owner)?;
            self.classes.get(names.first()?)
        });
        let Some(class) = class else {
            return Vec::new();
        };
        methods
            .iter()
            .filter_map(|(name, is_static, _)| {
                let table = if *is_static {
                    &class.statics
                } else {
                    &class.instances
                };
                table.get(name).cloned()
            })
            .collect()
    }

    /// Whether the static `method` of an already-indexed class has a body,
    /// so a forward reference to `owner.method` will bind once its module
    /// lowers.
    pub fn indexed_static_has_body(&self, owner: &str, method: &str) -> bool {
        self.classes
            .get(owner)
            .and_then(|c| c.statics.get(method))
            .is_some_and(|m| m.has_body)
    }

    /// The declared parameters of an indexed static as bare type names (see
    /// `StaticMethodSig::param_kinds`), as its signature takes them. Sizes a
    /// forward reference to a call that leaves trailing optional arguments out.
    pub fn indexed_static_param_kinds(
        &self,
        owner: &str,
        method: &str,
    ) -> Option<Vec<Option<String>>> {
        let sig = self.classes.get(owner)?.statics.get(method)?;
        Some(Self::slot_kinds(sig))
    }

    /// `param_kinds` with each Int the callee defaults itself as `NullInt`.
    fn slot_kinds(sig: &StaticMethodSig) -> Vec<Option<String>> {
        sig.param_kinds
            .iter()
            .zip(&sig.defaulted_ints)
            .map(|(kind, defaulted)| {
                if *defaulted {
                    Some("NullInt".to_string())
                } else {
                    kind.clone()
                }
            })
            .collect()
    }

    /// A parameter's default value when it is a literal.
    fn default_literal(p: &parser::FunctionParam) -> Option<parser::ExprKind> {
        Self::literal(p.default_value.as_deref()?)
    }

    /// An expression that is a literal, a negation folded in.
    fn literal(expr: &parser::Expr) -> Option<parser::ExprKind> {
        match &expr.kind {
            kind @ (parser::ExprKind::Int(_)
            | parser::ExprKind::Float(_)
            | parser::ExprKind::Bool(_)
            | parser::ExprKind::String(_)
            | parser::ExprKind::Null) => Some(kind.clone()),
            parser::ExprKind::Unary {
                op: parser::UnaryOp::Neg,
                expr,
            } => match expr.kind {
                parser::ExprKind::Int(v) => Some(parser::ExprKind::Int(-v)),
                parser::ExprKind::Float(v) => Some(parser::ExprKind::Float(-v)),
                _ => None,
            },
            _ => None,
        }
    }

    /// The literal defaults of a declared method's parameters, static first.
    pub fn declared_default_literals(
        &self,
        owner: &str,
        method: &str,
    ) -> Option<Vec<Option<parser::ExprKind>>> {
        let class = self.classes.get(owner)?;
        let sig = class
            .statics
            .get(method)
            .or_else(|| class.instances.get(method))?;
        Some(sig.default_literals.clone())
    }

    /// A plain Int parameter with a non-null default: annotated `Int`, or
    /// unannotated with an Int literal default.
    fn defaulted_int(p: &parser::FunctionParam) -> bool {
        if p.optional || crate::debug_flags::null_int_boxed() {
            return false;
        }
        let Some(default) = p.default_value.as_deref() else {
            return false;
        };
        let mut t = p.type_hint.as_ref();
        while let Some(ty) = t {
            match ty {
                parser::Type::Parenthesis { inner, .. } | parser::Type::Named { inner, .. } => {
                    t = Some(inner)
                }
                parser::Type::Path { path, .. } => {
                    return path.name == "Int" && !matches!(default.kind, parser::ExprKind::Null);
                }
                _ => return false,
            }
        }
        match &default.kind {
            parser::ExprKind::Int(_) => true,
            parser::ExprKind::Unary {
                op: parser::UnaryOp::Neg,
                expr,
            } => matches!(expr.kind, parser::ExprKind::Int(_)),
            _ => false,
        }
    }

    pub(crate) fn parameter_name(&self, owner: &str, method: &str, index: usize) -> Option<&str> {
        let class = self.classes.get(owner)?;
        let signature = class
            .statics
            .get(method)
            .or_else(|| class.instances.get(method))?;
        signature.param_names.get(index).map(String::as_str)
    }

    fn param_kind(p: &parser::FunctionParam) -> Option<String> {
        // `?x:Int`, `?x = 1` and `x:Int = null` are `Null<Int>`: a `NullInt`
        // slot. A nullable Float or Bool is a box slot.
        let null_of = |name: &str| {
            if name == "Int" && !crate::debug_flags::null_int_boxed() {
                "NullInt"
            } else {
                "Null"
            }
        };
        let nullable = p.optional
            || matches!(
                p.default_value.as_deref().map(|e| &e.kind),
                Some(parser::ExprKind::Null)
            );
        let mut t = p.type_hint.as_ref();
        while let Some(ty) = t {
            match ty {
                parser::Type::Optional { inner, .. }
                | parser::Type::Parenthesis { inner, .. }
                | parser::Type::Named { inner, .. } => t = Some(inner),
                parser::Type::Path { path, .. }
                    if nullable && matches!(path.name.as_str(), "Int" | "Float" | "Bool") =>
                {
                    return Some(null_of(path.name.as_str()).to_string());
                }
                parser::Type::Path { path, .. } => return Some(path.name.clone()),
                _ => break,
            }
        }
        let kind = match p.default_value.as_deref().map(|e| &e.kind)? {
            parser::ExprKind::Int(_) if nullable => null_of("Int"),
            parser::ExprKind::Float(_) | parser::ExprKind::Bool(_) if nullable => "Null",
            parser::ExprKind::Int(_) => "Int",
            parser::ExprKind::Float(_) => "Float",
            parser::ExprKind::Bool(_) => "Bool",
            parser::ExprKind::String(_) => "String",
            _ => return None,
        };
        Some(kind.to_string())
    }

    /// Record all class/abstract static signatures and typedef aliases in a
    /// parsed file. Idempotent per file.
    pub fn index_file(&mut self, file: &parser::HaxeFile) {
        if !self.indexed_files.insert(file.filename.clone()) {
            return;
        }
        let package = file
            .package
            .as_ref()
            .map(|p| p.path.join("."))
            .unwrap_or_default();
        let pack = file
            .package
            .as_ref()
            .map(|package| package.path.clone())
            .unwrap_or_default();
        let module = std::path::Path::new(&file.filename)
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("");
        for decl in &file.declarations {
            let name = match decl {
                parser::TypeDeclaration::Class(decl) => &decl.name,
                parser::TypeDeclaration::Interface(decl) => &decl.name,
                parser::TypeDeclaration::Abstract(decl) => &decl.name,
                parser::TypeDeclaration::Typedef(decl) => &decl.name,
                parser::TypeDeclaration::Enum(decl) => &decl.name,
                _ => continue,
            };
            let identity = (pack.clone(), Self::qualify(&package, module));
            let package = match module_private_package(&file.filename) {
                Some(private) if is_module_private(decl) => Self::qualify(&package, &private),
                _ => package.clone(),
            };
            self.declaration_modules
                .insert(Self::qualify(&package, name), identity.clone());
            self.declaration_modules.insert(
                Self::qualify(&package, &format!("{module}.{name}")),
                identity,
            );
            let source = match decl {
                parser::TypeDeclaration::Typedef(alias) => Some((
                    &alias.name,
                    &alias.type_params,
                    Some(alias.type_def.clone()),
                    true,
                )),
                parser::TypeDeclaration::Abstract(abstract_decl)
                    if abstract_decl
                        .meta
                        .iter()
                        .any(|meta| meta.name.trim_start_matches(':') == "multiType") =>
                {
                    Some((
                        &abstract_decl.name,
                        &abstract_decl.type_params,
                        abstract_decl.underlying.clone(),
                        false,
                    ))
                }
                _ => None,
            };
            if let Some((name, params, target, alias)) = source {
                self.type_sources.insert(
                    Self::qualify(&package, name),
                    TypeSourceSig {
                        package: file
                            .package
                            .as_ref()
                            .map(|p| p.path.clone())
                            .unwrap_or_default(),
                        imports: file.imports.clone(),
                        params: params.clone(),
                        target,
                        alias,
                    },
                );
            }
            self.index_declaration(&package, decl);
        }
    }

    fn index_declaration(&mut self, package: &str, decl: &parser::TypeDeclaration) {
        use parser::TypeDeclaration;
        self.index_declaration_members(package, decl);
        let (name, meta) = match decl {
            TypeDeclaration::Class(d) => (&d.name, &d.meta),
            TypeDeclaration::Interface(d) => (&d.name, &d.meta),
            TypeDeclaration::Abstract(d) => (&d.name, &d.meta),
            TypeDeclaration::Enum(d) => (&d.name, &d.meta),
            TypeDeclaration::Typedef(d) => (&d.name, &d.meta),
            _ => return,
        };
        fn dotted(expr: &parser::Expr) -> Option<String> {
            match &expr.kind {
                parser::ExprKind::Ident(name) => Some(name.clone()),
                parser::ExprKind::Field { expr, field, .. } => {
                    Some(format!("{}.{field}", dotted(expr)?))
                }
                _ => None,
            }
        }
        let usings: Vec<String> = meta
            .iter()
            .filter(|m| m.name.trim_start_matches(':') == "using")
            .flat_map(|m| m.params.iter())
            .filter_map(dotted)
            .collect();
        if usings.is_empty() {
            return;
        }
        if let Some(class) = self.classes.get_mut(&Self::qualify(package, name)) {
            class.usings = usings;
        }
    }

    fn index_declaration_members(&mut self, package: &str, decl: &parser::TypeDeclaration) {
        use parser::TypeDeclaration;
        match decl {
            TypeDeclaration::Class(c) => {
                let parent = c.extends.as_ref().and_then(Self::type_path_name);
                // Only a class that will own a MIR constructor may record one.
                // `extern` is a modifier, not a variant, so `extern class Host`
                // arrives here yet has no MIR body; it keeps the value wrap,
                // which is what makes `new String(s)` work today.
                let record_ctor = !c
                    .modifiers
                    .iter()
                    .any(|m| matches!(m, parser::Modifier::Extern));
                self.index_fields(package, &c.name, &c.fields, parent, record_ctor);
                let qname = Self::qualify(package, &c.name);
                if let Some(class) = self.classes.get_mut(&qname) {
                    if c.is_abstract {
                        for field in &c.fields {
                            if let parser::ClassFieldKind::Function(f) = &field.kind {
                                let is_static = field
                                    .modifiers
                                    .iter()
                                    .any(|m| matches!(m, parser::Modifier::Static));
                                if f.body.is_none() && !is_static && f.name != "new" {
                                    class.abstracts.insert(f.name.clone());
                                }
                            }
                        }
                    }
                    let declares_new = c.fields.iter().any(|field| match &field.kind {
                        parser::ClassFieldKind::Function(f) => f.name == "new",
                        _ => false,
                    });
                    let built = c.meta.iter().any(|m| {
                        matches!(
                            m.name.strip_prefix(':').unwrap_or(&m.name),
                            "build" | "autoBuild"
                        )
                    });
                    class.may_declare_new |= declares_new || built;
                    class.struct_init |= c
                        .meta
                        .iter()
                        .any(|m| m.name.trim_start_matches(':') == "structInit");
                    class.extends_type = c.extends.clone();
                    class.implements = c
                        .implements
                        .iter()
                        .filter_map(Self::type_path_name)
                        .collect();
                }
            }
            TypeDeclaration::Abstract(a) => {
                // Abstract constructors use their own lowering path rather
                // than the class allocation path recorded by this index.
                self.index_fields(package, &a.name, &a.fields, None, false);
                if let Some(metadata) = a
                    .meta
                    .iter()
                    .find(|metadata| metadata.name.trim_start_matches(':') == "forward")
                {
                    let names = metadata
                        .params
                        .iter()
                        .filter_map(|parameter| match &parameter.kind {
                            parser::ExprKind::Ident(name) | parser::ExprKind::String(name) => {
                                Some(name.clone())
                            }
                            _ => None,
                        })
                        .collect();
                    self.classes
                        .get_mut(&Self::qualify(package, &a.name))
                        .unwrap()
                        .forward_instances = Some(names);
                }
                if a.meta.iter().any(|metadata| {
                    metadata.name.strip_prefix(':').unwrap_or(&metadata.name) == "forward.new"
                }) && !a.fields.iter().any(|field| {
                    matches!(&field.kind, parser::ClassFieldKind::Function(function) if function.name == "new")
                })
                {
                    self.classes
                        .get_mut(&Self::qualify(package, &a.name))
                        .unwrap()
                        .forward_constructor =
                        Some(a.type_params.iter().map(|param| param.name.clone()).collect());
                }
                if let Some(metadata) = a.meta.iter().find(|metadata| {
                    metadata.name.strip_prefix(':').unwrap_or(&metadata.name) == "forwardStatics"
                }) {
                    let names = metadata
                        .params
                        .iter()
                        .filter_map(|parameter| match &parameter.kind {
                            parser::ExprKind::Ident(name) | parser::ExprKind::String(name) => {
                                Some(name.clone())
                            }
                            _ => None,
                        })
                        .collect();
                    self.classes
                        .get_mut(&Self::qualify(package, &a.name))
                        .unwrap()
                        .forward_statics = Some(names);
                }
            }
            TypeDeclaration::Interface(interface) => {
                self.index_fields(package, &interface.name, &interface.fields, None, false);
                let mut names: Vec<_> = interface
                    .fields
                    .iter()
                    .filter_map(|field| {
                        if let parser::ClassFieldKind::Function(function) = &field.kind {
                            Some(function.name.clone())
                        } else {
                            None
                        }
                    })
                    .collect();
                for field in &interface.fields {
                    if let parser::ClassFieldKind::Property {
                        name,
                        getter,
                        setter,
                        ..
                    } = &field.kind
                    {
                        for accessor in [getter, setter] {
                            if let parser::PropertyAccess::Custom(accessor) = accessor {
                                let method = if accessor == "get" || accessor == "set" {
                                    format!("{accessor}_{name}")
                                } else {
                                    accessor.clone()
                                };
                                if !names.contains(&method) {
                                    names.push(method);
                                }
                            }
                        }
                    }
                }
                let parents = interface
                    .extends
                    .iter()
                    .filter_map(Self::type_path_name)
                    .collect();
                let qname = Self::qualify(package, &interface.name);
                self.classes.get_mut(&qname).unwrap().interface = Some((parents, names));
            }
            TypeDeclaration::Typedef(t) => {
                // Only straight `typedef A = pkg.B` renames participate in
                // class lookup (e.g. `haxe.io.Bytes = rayzor.Bytes`).
                if let parser::Type::Path { path, .. } = &t.type_def {
                    let alias = Self::qualify(package, &t.name);
                    // An unqualified target names a type in the SAME package
                    // (`private typedef __Int64 = ___Int64` inside `haxe`).
                    // Classes are indexed under qualified names, so a bare
                    // target would never match one.
                    let target = if path.package.is_empty() {
                        Self::qualify(package, &path.name)
                    } else {
                        format!("{}.{}", path.package.join("."), path.name)
                    };
                    if alias != target {
                        self.aliases.insert(alias, target);
                    }
                }
            }
            // `#if` blocks are expanded by the preprocessor before parsing;
            // a residual Conditional matches lowering's skip.
            _ => {}
        }
    }

    /// Qualified name written in a `Type::Path` (`pk.Base` / `Base`).
    fn type_path_name(ty: &parser::Type) -> Option<String> {
        let parser::Type::Path { path, .. } = ty else {
            return None;
        };
        let mut name = path.package.join(".");
        if !name.is_empty() {
            name.push('.');
        }
        name.push_str(&path.name);
        Some(name)
    }

    fn index_fields(
        &mut self,
        package: &str,
        class_name: &str,
        fields: &[parser::ClassField],
        extends: Option<String>,
        record_ctor: bool,
    ) {
        let qname = Self::qualify(package, class_name);
        let fresh = !self.classes.contains_key(&qname);
        let entry = self.classes.entry(qname.clone()).or_default();
        if fresh {
            entry.extends = extends;
            entry.package = package.to_string();
        }
        for field in fields {
            let is_static = field
                .modifiers
                .iter()
                .any(|m| matches!(m, parser::Modifier::Static));
            let parser::ClassFieldKind::Function(func) = &field.kind else {
                // Data field: var/final/property. First declaration wins
                // (mirrors the or_insert method tables).
                let stored = match &field.kind {
                    parser::ClassFieldKind::Property { getter, setter, .. } => {
                        matches!(
                            getter,
                            parser::PropertyAccess::Default | parser::PropertyAccess::Null
                        ) || matches!(
                            setter,
                            parser::PropertyAccess::Default | parser::PropertyAccess::Null
                        ) || field
                            .meta
                            .iter()
                            .any(|meta| meta.name.trim_start_matches(':') == "isVar")
                    }
                    _ => true,
                };
                if !is_static && fresh && stored {
                    entry.instance_field_count += 1;
                }
                let initialiser = match &field.kind {
                    parser::ClassFieldKind::Var { name, expr, .. }
                    | parser::ClassFieldKind::Final { name, expr, .. }
                    | parser::ClassFieldKind::Property { name, expr, .. } => {
                        expr.as_ref().map(|expr| (name, expr))
                    }
                    _ => None,
                };
                if let Some((name, expr)) = initialiser
                    && !is_static
                {
                    if record_ctor {
                        entry.instance_inits = true;
                    }
                    if let Some(literal) = Self::literal(expr) {
                        entry.field_literals.entry(name.clone()).or_insert(literal);
                    }
                }
                continue;
            };
            if func.name == "new" {
                // Recorded separately so the method tables stay keyed by
                // callable name; first declaration wins, like the tables below.
                // `body.is_some()` is load-bearing: a bodyless `new` is a
                // declaration with no definition, so its stub would never bind.
                let ctor_is_extern = field
                    .modifiers
                    .iter()
                    .any(|m| matches!(m, parser::Modifier::Extern));
                if record_ctor
                    && func.body.is_some()
                    && !ctor_is_extern
                    && entry.ctor_params.is_none()
                {
                    entry.ctor_params = Some(func.params.len());
                    entry.ctor_signature = Some((
                        func.params.iter().map(|p| p.name.clone()).collect(),
                        func.params.iter().map(Self::default_literal).collect(),
                    ));
                }
                continue;
            }
            if !is_static
                && field
                    .modifiers
                    .iter()
                    .any(|m| matches!(m, parser::Modifier::Override))
            {
                entry.overrides.insert(func.name.clone());
            }
            for metadata in &field.meta {
                if !matches!(metadata.name.as_str(), "op" | "resolve") {
                    continue;
                }
                let key = match metadata.params.first().map(|p| &p.kind) {
                    Some(parser::ExprKind::Binary { op, .. }) => match op {
                        parser::BinaryOp::NotEq => "Ne".to_string(),
                        op => format!("{op:?}"),
                    },
                    Some(parser::ExprKind::Unary { op, .. }) => format!("Unary{op:?}"),
                    Some(parser::ExprKind::Field { .. }) => "a.b".to_string(),
                    None if metadata.name == "resolve" => "a.b".to_string(),
                    _ => continue,
                };
                let methods = entry.operators.entry(key).or_default();
                if !methods.iter().any(|(name, _, _)| name == &func.name) {
                    methods.push((
                        func.name.clone(),
                        is_static,
                        field.meta.iter().any(|m| m.name == "commutative"),
                    ));
                }
            }
            let table = if is_static {
                &mut entry.statics
            } else {
                &mut entry.instances
            };
            table
                .entry(func.name.clone())
                .or_insert_with(|| StaticMethodSig {
                    package: package
                        .split('.')
                        .filter(|part| !part.is_empty())
                        .map(str::to_owned)
                        .collect(),
                    param_names: func.params.iter().map(|param| param.name.clone()).collect(),
                    params: func.params.iter().map(|p| p.type_hint.clone()).collect(),
                    return_type: func
                        .return_type
                        .clone()
                        .or_else(|| returned_literal_type(func))
                        .or_else(|| {
                            // Read from other files, so the class's own name is qualified.
                            let mut hint = returned_field_hint(func, fields)?.clone();
                            if let parser::Type::Path { path, .. } = &mut hint {
                                if path.package.is_empty() && path.name == class_name {
                                    path.package = package
                                        .split('.')
                                        .filter(|p| !p.is_empty())
                                        .map(str::to_string)
                                        .collect();
                                }
                            }
                            Some(hint)
                        }),
                    has_body: func.body.is_some(),
                    is_macro: field.modifiers.contains(&parser::Modifier::Macro),
                    param_kinds: func.params.iter().map(Self::param_kind).collect(),
                    type_params: func.type_params.clone(),
                    optional: func
                        .params
                        .iter()
                        .map(|p| p.optional || p.default_value.is_some())
                        .collect(),
                    defaulted_ints: func.params.iter().map(Self::defaulted_int).collect(),
                    default_literals: func.params.iter().map(Self::default_literal).collect(),
                });
        }
        self.bare_to_qualified
            .entry(class_name.to_string())
            .or_default()
            .insert(qname);
    }

    pub(crate) fn qualify(package: &str, name: &str) -> String {
        if package.is_empty() {
            name.to_string()
        } else {
            format!("{}.{}", package, name)
        }
    }

    /// Find the declared signature of `class_name::method`. `class_name` may
    /// be qualified or bare. Follows typedef aliases. A bare name resolves
    /// only when exactly ONE indexed class both carries that bare name and
    /// declares the method — never a guess among candidates.
    ///
    /// `resolve_file` maps a qualified name to its source path so a
    /// not-yet-indexed declaring file can be parsed on demand with the same
    /// preprocessor config as the main pipeline.
    pub fn resolve(
        &mut self,
        class_name: &str,
        method: &str,
        is_static: bool,
        resolve_file: &dyn Fn(&str) -> Option<std::path::PathBuf>,
    ) -> Option<StaticMethodSig> {
        let key = self.declaring_class(class_name, method, is_static, resolve_file)?;
        self.classes
            .get(&key)?
            .table(is_static)
            .get(method)
            .cloned()
    }

    /// The nearest ancestor's declaration of the instance method `method`
    /// that states a return type, starting above the class `resolve` finds
    /// declaring it.
    pub fn inherited_return(
        &mut self,
        class_name: &str,
        method: &str,
        resolve_file: &dyn Fn(&str) -> Option<std::path::PathBuf>,
    ) -> Option<StaticMethodSig> {
        let mut current = self.declaring_class(class_name, method, false, resolve_file)?;
        let mut seen = BTreeSet::new();
        while seen.insert(current.clone()) {
            let parent = self.parent_of(&current)?;
            self.ensure_indexed(&parent, resolve_file);
            if let Some(sig) = self.classes.get(&parent)?.instances.get(method)
                && sig.return_type.is_some()
            {
                return Some(sig.clone());
            }
            current = parent;
        }
        None
    }

    /// The index key of the class `resolve` reads `method` from.
    fn declaring_class(
        &mut self,
        class_name: &str,
        method: &str,
        is_static: bool,
        resolve_file: &dyn Fn(&str) -> Option<std::path::PathBuf>,
    ) -> Option<String> {
        // Direct name, following typedef aliases (`haxe.io.Bytes → rayzor.Bytes`).
        let mut name = class_name.to_string();
        for _ in 0..4 {
            self.ensure_indexed(&name, resolve_file);
            if self
                .classes
                .get(&name)
                .is_some_and(|c| c.table(is_static).contains_key(method))
            {
                return Some(name);
            }
            match self.aliases.get(&name) {
                Some(target) => name = target.clone(),
                None => break,
            }
        }

        // Bare-name resolution: import-created / phantom class symbols often
        // carry no package (`Bytes`, `Int64`). Index the standard homes such
        // a bare stdlib name may live under (the same prefix set the
        // on-demand import loader tries) plus any typedef alias whose bare
        // tail matches, then require a UNIQUE declaring class.
        if !class_name.contains('.') {
            const BARE_STDLIB_PREFIXES: &[&str] = &[
                "haxe",
                "haxe.io",
                "haxe.ds",
                "haxe.iterators",
                "haxe.exceptions",
                "sys",
                "sys.thread",
                "sys.net",
                "rayzor",
                "rayzor.ds",
                "rayzor.concurrent",
            ];
            for prefix in BARE_STDLIB_PREFIXES {
                self.ensure_indexed(&format!("{}.{}", prefix, class_name), resolve_file);
            }
            let alias_targets: Vec<String> = self
                .aliases
                .iter()
                .filter(|(alias, _)| alias.rsplit('.').next() == Some(class_name))
                .map(|(_, target)| target.clone())
                .collect();
            for target in alias_targets {
                self.ensure_indexed(&target, resolve_file);
            }

            let candidates: Vec<&String> = self
                .bare_to_qualified
                .get(class_name)
                .map(|set| {
                    set.iter()
                        .filter(|q| {
                            self.classes
                                .get(*q)
                                .is_some_and(|c| c.table(is_static).contains_key(method))
                        })
                        .collect()
                })
                .unwrap_or_default();
            if let [only] = candidates.as_slice() {
                return Some((*only).clone());
            }
        }
        None
    }

    /// Total instance slots for `class_name`: own declared fields plus every
    /// ancestor's. Used to size an allocation when a `new` lowers before its
    /// class does. An unresolvable ancestor yields None rather than a partial
    /// count, which would under-allocate and corrupt the heap.
    pub fn instance_field_count(
        &mut self,
        class_name: &str,
        resolve_file: &dyn Fn(&str) -> Option<std::path::PathBuf>,
    ) -> Option<usize> {
        let mut total = 0usize;
        let mut next = Some(class_name.to_string());
        let mut seen: BTreeSet<String> = BTreeSet::new();
        while let Some(name) = next {
            if !seen.insert(name.clone()) {
                break; // cyclic `extends` — stop rather than spin
            }
            self.ensure_indexed_from_known_files(&name);
            let (own, parent, pkg) = self.resolve_class_entry(&name, resolve_file)?;
            total += own;
            next = parent.map(|p| self.qualify_parent(p, &pkg));
        }
        Some(total)
    }

    /// (own field count, parent name, declaring package) for a class,
    /// following typedef aliases and the unambiguous bare-name form.
    fn resolve_class_entry(
        &mut self,
        class_name: &str,
        resolve_file: &dyn Fn(&str) -> Option<std::path::PathBuf>,
    ) -> Option<(usize, Option<String>, String)> {
        let mut name = class_name.to_string();
        for _ in 0..4 {
            self.ensure_indexed(&name, resolve_file);
            if let Some(class) = self.classes.get(&name) {
                return Some((
                    class.instance_field_count,
                    class.extends.clone(),
                    class.package.clone(),
                ));
            }
            match self.aliases.get(&name) {
                Some(target) => name = target.clone(),
                None => break,
            }
        }
        if !class_name.contains('.') {
            let candidates: Vec<&String> = self
                .bare_to_qualified
                .get(class_name)
                .map(|set| set.iter().collect())
                .unwrap_or_default();
            if let [only] = candidates.as_slice() {
                return self
                    .classes
                    .get(*only)
                    .map(|c| (c.instance_field_count, c.extends.clone(), c.package.clone()));
            }
        }
        None
    }

    /// Parse and index the file declaring `name` if it hasn't been seen.
    /// Failed resolutions are cached and never retried.
    fn ensure_indexed(
        &mut self,
        name: &str,
        resolve_file: &dyn Fn(&str) -> Option<std::path::PathBuf>,
    ) {
        if self.classes.contains_key(name)
            || self.aliases.contains_key(name)
            || self.parse_misses.contains(name)
        {
            return;
        }
        let parsed = resolve_file(name)
            .or_else(|| private_type_module(name).and_then(|module| resolve_file(&module)))
            .and_then(|path| std::fs::read_to_string(&path).ok().map(|src| (path, src)))
            .and_then(|(path, src)| {
                parser::haxe_parser::parse_haxe_file_with_config(
                    &path.to_string_lossy(),
                    &src,
                    true,
                    false,
                    if self.stdlib_paths.iter().any(|root| {
                        let root = root.canonicalize().unwrap_or_else(|_| root.clone());
                        path.canonicalize()
                            .unwrap_or_else(|_| path.clone())
                            .starts_with(root)
                    }) {
                        &self.stdlib_preprocessor
                    } else {
                        &self.preprocessor
                    },
                )
                .ok()
            });
        match parsed {
            Some(mut file) => {
                crate::tast::ast_lowering::module_statics::desugar(&mut file);
                crate::tast::ast_lowering::coroutines::desugar(&mut file);
                self.index_file(&file);
            }
            None => {
                self.parse_misses.insert(name.to_string());
            }
        }
        // The parse may still not declare `name` itself (e.g. the file only
        // holds a typedef for it) — record a miss so we don't re-parse.
        if !self.classes.contains_key(name) && !self.aliases.contains_key(name) {
            self.parse_misses.insert(name.to_string());
        }
    }
}

/// The sole explicit return expression of a method body.
fn returned_expression(func: &parser::haxe_ast::Function) -> Option<&parser::Expr> {
    use parser::haxe_ast::{BlockElement, ExprKind};
    let mut returned = func.body.as_deref()?;
    let mut saw_return = false;
    loop {
        returned = match &returned.kind {
            ExprKind::Return(Some(e)) if !saw_return => {
                saw_return = true;
                e
            }
            ExprKind::Block(elements) if elements.len() == 1 && !saw_return => match &elements[0] {
                BlockElement::Expr(e) => e,
                _ => return None,
            },
            _ => break,
        };
    }
    if !saw_return {
        return None;
    }
    Some(returned)
}

fn returned_literal_type(func: &parser::haxe_ast::Function) -> Option<parser::Type> {
    let returned = returned_expression(func)?;
    let name = match returned.kind {
        parser::ExprKind::Int(_) => "Int",
        parser::ExprKind::Float(_) => "Float",
        parser::ExprKind::Bool(_) => "Bool",
        parser::ExprKind::String(_) => "String",
        _ => return None,
    };
    Some(parser::Type::Path {
        path: parser::TypePath {
            package: Vec::new(),
            name: name.to_string(),
            sub: None,
        },
        params: Vec::new(),
        span: returned.span,
    })
}

/// The declared type of a returned field, unless a parameter shadows it.
pub(crate) fn returned_field_hint<'f>(
    func: &parser::haxe_ast::Function,
    fields: &'f [parser::ClassField],
) -> Option<&'f parser::Type> {
    use parser::haxe_ast::ExprKind;
    let returned = returned_expression(func)?;
    let name = match &returned.kind {
        ExprKind::Ident(n) => n,
        ExprKind::Field { expr, field, .. } if matches!(expr.kind, ExprKind::This) => field,
        _ => return None,
    };
    if func.params.iter().any(|p| &p.name == name) {
        return None;
    }
    fields.iter().find_map(|f| match &f.kind {
        parser::ClassFieldKind::Var {
            name: n, type_hint, ..
        }
        | parser::ClassFieldKind::Final {
            name: n, type_hint, ..
        }
        | parser::ClassFieldKind::Property {
            name: n, type_hint, ..
        } if n == name => type_hint.as_ref(),
        _ => None,
    })
}

#[cfg(test)]
mod preprocessor_tests {
    use super::*;

    #[test]
    fn on_demand_signatures_keep_project_values_out_of_stdlib_parses() {
        let root =
            std::env::temp_dir().join(format!("rayzor-signature-defines-{}", std::process::id()));
        std::fs::create_dir_all(root.join("std")).unwrap();
        let user = root.join("Guarded.hx");
        let stdlib = root.join("std/Standard.hx");
        std::fs::write(&user, "#if (window_lib == \"0.3.1\")\nclass Guarded { public static function value():Int return 1; }\n#end\n").unwrap();
        std::fs::write(&stdlib, "#if window_lib\nclass Standard { public static function value():String return 'wrong'; }\n#else\nclass Standard { public static function value():Int return 1; }\n#end\n").unwrap();
        let mut index = StaticSigIndex {
            stdlib_paths: vec![root.join("std")],
            ..Default::default()
        };
        index.preprocessor.define("window-lib=0.3.1");
        for (name, path) in [("Standard", stdlib), ("Guarded", user)] {
            let sig = index
                .resolve(name, "value", true, &|_| Some(path.clone()))
                .unwrap();
            assert!(
                matches!(sig.return_type, Some(parser::Type::Path { ref path, .. }) if path.name == "Int"),
                "{name}"
            );
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_private_abstract_is_found_through_its_module() {
        let root = std::env::temp_dir().join(format!(
            "rayzor-private-abstract-index-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(root.join("p")).unwrap();
        let module = root.join("p/Mod.hx");
        std::fs::write(
            &module,
            "package p;\n@:forward(substring)\nprivate abstract Cell(String) {}\nclass Mod {}\n",
        )
        .unwrap();
        let mut index = StaticSigIndex::default();
        let resolve = |name: &str| (name == "p.Mod").then(|| module.clone());
        assert_eq!(
            index.declaration_module("p._Mod.Cell", &resolve),
            Some((vec!["p".to_string()], "p.Mod".to_string()))
        );
        assert!(index.forwards_instance("p._Mod.Cell", "substring"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn only_a_plain_private_abstract_is_scoped_to_its_module() {
        let index = StaticSigIndex::default();
        let source = "package p;
private abstract A(Int) {}
private enum abstract B(Int) {}
@:enum private abstract C(Int) {}
abstract D(Int) {}
class Mod {}
";
        let file = parser::haxe_parser::parse_haxe_file_with_config(
            "p/Mod.hx",
            source,
            true,
            false,
            &index.preprocessor,
        )
        .unwrap();
        let scoped: Vec<(String, bool)> = file
            .declarations
            .iter()
            .filter_map(|decl| match decl {
                parser::TypeDeclaration::Abstract(a) => {
                    Some((a.name.clone(), is_module_private(decl)))
                }
                _ => None,
            })
            .collect();
        let expected = [("A", true), ("B", false), ("C", false), ("D", false)]
            .map(|(name, private)| (name.to_string(), private));
        assert_eq!(scoped, expected);
    }
}

/// The `_Module` segment Haxe paths a user module's private types under
/// (`pack._Module.Name`). Standard-library modules keep their private types at
/// package level: runtime type ids are derived from those names.
pub(crate) fn module_private_package(filename: &str) -> Option<String> {
    if filename.contains("haxe-std/") || filename.contains("haxe-std\\") {
        return None;
    }
    let stem = std::path::Path::new(filename).file_stem()?.to_str()?;
    Some(format!("_{stem}"))
}

/// The module `pack.Module` that declares the private type `pack._Module.Name`.
fn private_type_module(name: &str) -> Option<String> {
    let mut segments: Vec<&str> = name.split('.').collect();
    segments.pop()?;
    let module = segments.pop()?.strip_prefix('_')?;
    module
        .starts_with(|c: char| c.is_ascii_uppercase())
        .then_some(())?;
    segments.push(module);
    Some(segments.join("."))
}

/// A private class, typedef or plain abstract, the declarations scoped to
/// their module. A `@:generic` template stays at package level, where its
/// instances find it; an enum abstract's values are bare names of the root scope.
pub(crate) fn is_module_private(decl: &parser::TypeDeclaration) -> bool {
    let access = match decl {
        parser::TypeDeclaration::Class(d)
            if !d
                .meta
                .iter()
                .any(|m| m.name.trim_start_matches(':') == "generic") =>
        {
            &d.access
        }
        parser::TypeDeclaration::Typedef(d) => &d.access,
        parser::TypeDeclaration::Abstract(d) if is_module_private_abstract(d) => &d.access,
        _ => return false,
    };
    matches!(access, Some(parser::Access::Private))
}

/// A private abstract that is not an enum abstract.
pub(crate) fn is_module_private_abstract(decl: &parser::AbstractDecl) -> bool {
    matches!(decl.access, Some(parser::Access::Private))
        && !decl.is_enum_abstract
        && !decl
            .meta
            .iter()
            .any(|m| m.name.trim_start_matches(':') == "enum")
}
