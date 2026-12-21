//! Class Registry for Macro Interpreter
//!
//! Scans parsed HaxeFiles for class declarations and stores their methods/constructors
//! as AST bodies. The macro interpreter consults this registry as a fallback when
//! hardcoded class dispatch (Std, Math, etc.) doesn't match.

use super::value::ObjectFields;
use parser::{
    Access, ClassFieldKind, Expr, FunctionParam, HaxeFile, Metadata, Modifier, TypeDeclaration,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
mod shared_map;
mod snapshot;
use shared_map::SharedMap;

pub struct MethodSignature {
    pub function: parser::Function,
    pub is_static: bool,
    pub is_extern: bool,
}

/// Info about a single method (static or instance)
pub struct MethodInfo {
    pub name: String,
    pub params: Vec<FunctionParam>,
    pub body: Arc<Expr>,
    pub is_static: bool,
    pub is_inline: bool,
    pub return_type: Option<parser::Type>,
    pub owner: String,
    pub location: crate::tast::SourceLocation,
}

/// Info about a single field variable
pub struct FieldVarInfo {
    pub name: String,
    pub init_expr: Option<Arc<Expr>>,
    pub is_static: bool,
}

/// Info about a registered class
pub struct ClassInfo {
    /// Path of the defining file.
    pub source_file: String,
    pub name: String,
    pub qualified_name: String,
    pub constructor: Option<MethodInfo>,
    pub static_methods: BTreeMap<String, MethodInfo>,
    pub instance_methods: BTreeMap<String, MethodInfo>,
    pub instance_vars: Vec<FieldVarInfo>,
    pub static_vars: Vec<FieldVarInfo>,
    pub imports: Arc<BTreeMap<String, String>>,
    pub parent: Option<String>,
    pub abstract_decl: Option<Arc<parser::AbstractDecl>>,
    pub field_types: BTreeMap<String, parser::Type>,
    pub method_signatures: BTreeMap<String, MethodSignature>,
    /// Properties read through a `get_<name>` accessor.
    pub getters: BTreeSet<String>,
    source_view: Option<Arc<std::sync::OnceLock<Option<Box<ClassRegistry>>>>>,
}

pub(crate) struct GenericBuildInfo {
    pub class: parser::ClassDecl,
    pub pack: Vec<String>,
    pub module: String,
    pub imports: BTreeMap<String, String>,
}

struct TypeDefinition {
    qualified_name: String,
    source_file: String,
    runtime_class: bool,
    parents: Vec<String>,
    /// `ClassType.isInterface`, `superClass` and `interfaces`, by qualified name.
    is_interface: bool,
    super_class: Option<String>,
    interfaces: Vec<String>,
    /// Declared type parameter names, for `ClassType.params`.
    type_params: Vec<String>,
    module: String,
    metadata: Vec<Metadata>,
    fields: Vec<FieldDefinition>,
    is_abstract: bool,
    is_enum_abstract: bool,
    constructors: BTreeMap<String, (usize, usize)>,
    /// Enum constructor names in declaration order.
    constructor_order: Vec<String>,
    /// Each constructor's declared parameter types, `None` where omitted.
    constructor_params: BTreeMap<String, Vec<Option<parser::Type>>>,
}

impl TypeDefinition {
    /// Classes, interfaces and enums are values (`Class<T>`, `Enum<T>`) at macro time.
    fn has_runtime_value(&self) -> bool {
        self.runtime_class || !self.constructor_order.is_empty()
    }
}

struct FieldDefinition {
    name: String,
    span: parser::Span,
    metadata: Vec<Metadata>,
    is_static: bool,
    is_enum_value: bool,
    init_expr: Option<Arc<Expr>>,
}

/// Registry of all known classes for macro interpretation.
///
/// Built from parsed HaxeFiles (stdlib + imports + user files) before macro expansion.
/// Macro-time static values, `Class.field` → value, shared by every
/// registry of one compile.
pub type MacroStatics = Arc<std::sync::Mutex<BTreeMap<String, super::value::MacroValue>>>;

/// Type definitions read from the class path while macros run.
#[derive(Default)]
struct Reflected {
    /// By the name asked about; `None` where the module declares no such type.
    by_name: BTreeMap<String, Option<Arc<TypeDefinition>>>,
    /// By each definition's own name: the one under the least `by_name` key.
    by_qualified_name: std::collections::HashMap<String, (String, Arc<TypeDefinition>)>,
}

impl Reflected {
    fn insert(&mut self, name: String, definition: Option<Arc<TypeDefinition>>) {
        if let Some(definition) = &definition {
            let held = self
                .by_qualified_name
                .entry(definition.qualified_name.clone())
                .or_insert_with(|| (name.clone(), Arc::clone(definition)));
            if name <= held.0 {
                *held = (name.clone(), Arc::clone(definition));
            }
        }
        self.by_name.insert(name, definition);
    }

    fn qualified(&self, qualified_name: &str) -> Option<Arc<TypeDefinition>> {
        self.by_qualified_name
            .get(qualified_name)
            .map(|(_, definition)| Arc::clone(definition))
    }
}

/// The interpreter falls back to this registry when hardcoded class dispatch doesn't match.
pub struct ClassRegistry {
    snapshot: Option<Arc<ClassRegistry>>,
    /// qualified_name → ClassInfo
    classes: SharedMap<Arc<ClassInfo>>,
    using_members: SharedMap<Vec<String>>,
    aliases: SharedMap<(parser::Type, Arc<BTreeMap<String, String>>)>,
    /// short_name → qualified_name (for unambiguous lookups)
    short_name_index: SharedMap<String>,
    type_definitions: SharedMap<Arc<TypeDefinition>>,
    runtime_short_names: std::sync::OnceLock<BTreeMap<String, Option<String>>>,
    reflected_definitions: std::sync::Mutex<Reflected>,
    /// Module paths with no file on the class path.
    missing_modules: std::sync::Mutex<std::collections::BTreeSet<String>>,
    enum_constants: SharedMap<std::collections::BTreeSet<String>>,
    enum_constructors: SharedMap<BTreeMap<String, usize>>,
    generic_builds: SharedMap<Arc<GenericBuildInfo>>,
    /// Static variables' current values, `Class.field` → value. Shared by
    /// every macro call of the compile, as macro-time statics are.
    statics: MacroStatics,
    pub(super) dependencies: super::dependencies::Dependencies,
    resources: super::assets::Resources,
    class_paths: Vec<std::path::PathBuf>,
    defines: BTreeMap<String, String>,
    source_overrides: Arc<BTreeMap<std::path::PathBuf, String>>,
    reflection_config: Option<(
        parser::preprocessor::PreprocessorConfig,
        parser::preprocessor::PreprocessorConfig,
        Vec<std::path::PathBuf>,
    )>,
    /// Registering macro-context views: a type keeps the metadata its
    /// ordinary parse gave it, which `#if !macro` may hide from the view.
    registering_views: bool,
}

impl Default for ClassRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ClassRegistry {
    pub fn new() -> Self {
        Self {
            snapshot: None,
            classes: Default::default(),
            aliases: Default::default(),
            using_members: Default::default(),
            short_name_index: Default::default(),
            type_definitions: Default::default(),
            runtime_short_names: Default::default(),
            reflected_definitions: Default::default(),
            missing_modules: Default::default(),
            enum_constants: Default::default(),
            enum_constructors: Default::default(),
            generic_builds: Default::default(),
            statics: MacroStatics::default(),
            dependencies: Default::default(),
            resources: Default::default(),
            class_paths: Vec::new(),
            defines: BTreeMap::new(),
            source_overrides: Default::default(),
            reflection_config: None,
            registering_views: false,
        }
    }

    pub(crate) fn use_snapshot(&mut self, snapshot: Arc<ClassRegistry>) {
        self.snapshot = Some(snapshot);
    }

    /// Starts a registry holding no declarations of its own from those of
    /// `earlier`, as though its files were registered here first.
    pub(crate) fn start_from(&mut self, earlier: &mut ClassRegistry) {
        debug_assert!(self.type_definitions.is_empty() && self.classes.is_empty());
        self.classes = earlier.classes.share();
        self.using_members = earlier.using_members.share();
        self.aliases = earlier.aliases.share();
        self.short_name_index = earlier.short_name_index.share();
        self.type_definitions = earlier.type_definitions.share();
        self.enum_constants = earlier.enum_constants.share();
        self.enum_constructors = earlier.enum_constructors.share();
        self.generic_builds = earlier.generic_builds.share();
    }

    /// The types `using module` brings into scope.
    pub(super) fn using_members(&self, module: &str) -> Option<&Vec<String>> {
        self.using_members.get(module)
    }

    pub(crate) fn find_alias(
        &self,
        name: &str,
    ) -> Option<&(parser::Type, Arc<BTreeMap<String, String>>)> {
        self.aliases
            .get(name)
            .or_else(|| self.snapshot.as_ref()?.find_alias(name))
    }

    fn definition(&self, name: &str) -> Option<&Arc<TypeDefinition>> {
        self.type_definitions
            .get(name)
            .or_else(|| self.snapshot.as_ref()?.definition(name))
    }

    /// Class `name` is `@:structInit`: an object literal of its type is an instance.
    pub(crate) fn is_struct_init(&self, name: &str) -> bool {
        self.definition(name).is_some_and(|definition| {
            definition
                .metadata
                .iter()
                .any(|meta| meta.name.trim_start_matches(':') == "structInit")
        })
    }

    /// The module that declares type `name`.
    pub(crate) fn module_of(&self, name: &str) -> Option<String> {
        self.definition(name)
            .map(|definition| definition.module.clone())
            .or_else(|| self.class_path_definition(name).map(|d| d.module.clone()))
    }

    /// Snapshot declarations load executable macro-view bodies only on demand.
    pub fn find_executable_class(&self, name: &str) -> Option<&ClassInfo> {
        let class = self.find_class(name)?;
        let Some(view) = &class.source_view else {
            return Some(class);
        };
        // Source loading can yield to another page requesting the same view.
        // Publish the completed value without holding the initialization lock.
        if view.get().is_none() {
            let declarations = (|| {
                let path = std::path::PathBuf::from(&class.source_file);
                let path = path.canonicalize().unwrap_or(path);
                let source = self
                    .source_overrides
                    .get(&path)
                    .cloned()
                    .or_else(|| std::fs::read_to_string(&path).ok())?;
                self.dependencies.register_source(&path);
                self.dependencies.register_content(&path, source.as_bytes());
                let mut config = self
                    .reflection_config
                    .as_ref()
                    .map(|(_, stdlib, _)| stdlib.clone())
                    .unwrap_or_default();
                config.defines.insert("macro".into());
                let mut file = parser::haxe_parser::parse_haxe_file_with_config(
                    &path.to_string_lossy(),
                    &source,
                    true,
                    true,
                    &config,
                )
                .ok()?;
                crate::tast::ast_lowering::module_statics::desugar(&mut file);
                let mut declarations = ClassRegistry::new();
                declarations.register_file(&file);
                Some(Box::new(declarations))
            })();
            let _ = view.set(declarations);
        }
        view.get()?.as_ref()?.find_class(&class.qualified_name)
    }

    pub(crate) fn find_loaded_class(&self, name: &str) -> Option<&ClassInfo> {
        let class = self.find_class(name)?;
        match &class.source_view {
            None => Some(class),
            Some(view) => view.get()?.as_ref()?.find_class(&class.qualified_name),
        }
    }

    pub fn method_signature(&self, owner: &str, name: &str) -> Option<&MethodSignature> {
        let mut owner = owner.to_string();
        for _ in 0..64 {
            if self.find_class(&owner).is_some() {
                break;
            }
            let (parser::Type::Path { path, .. }, imports) = self.find_alias(&owner)? else {
                return None;
            };
            owner = if path.package.is_empty() {
                imports
                    .get(&path.name)
                    .cloned()
                    .unwrap_or_else(|| path.name.clone())
            } else {
                path.package
                    .iter()
                    .chain(std::iter::once(&path.name))
                    .chain(path.sub.iter())
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(".")
            };
        }
        let mut class = self.find_class(&owner)?;
        for _ in 0..128 {
            if let Some(method) = class.method_signatures.get(name) {
                return Some(method);
            }
            class = self.find_class(class.parent.as_deref()?)?;
        }
        None
    }

    /// Read and write macro-time statics in `statics`, the compile's shared
    /// store, instead of a store of this registry's own.
    pub fn use_statics(&mut self, statics: MacroStatics) {
        self.statics = statics;
    }

    pub fn use_dependencies(&mut self, dependencies: super::dependencies::Dependencies) {
        self.dependencies = dependencies;
    }

    pub(crate) fn use_resources(&mut self, resources: super::assets::Resources) {
        self.resources = resources;
    }

    pub fn set_class_paths(&mut self, paths: Vec<std::path::PathBuf>) {
        self.class_paths = paths;
    }

    pub fn set_defines(&mut self, defines: BTreeMap<String, String>) {
        self.defines = defines;
    }

    pub fn set_source_overrides(&mut self, sources: Arc<BTreeMap<std::path::PathBuf, String>>) {
        self.source_overrides = sources;
    }

    pub(crate) fn set_reflection_config(
        &mut self,
        project: parser::preprocessor::PreprocessorConfig,
        stdlib: parser::preprocessor::PreprocessorConfig,
        paths: Vec<std::path::PathBuf>,
    ) {
        self.reflection_config = Some((
            project,
            stdlib,
            paths
                .into_iter()
                .map(|path| path.canonicalize().unwrap_or(path))
                .collect(),
        ));
    }

    pub(crate) fn macro_context(&self) -> super::context_api::MacroContext {
        let mut context = super::context_api::MacroContext::new();
        context.class_paths = self.class_paths.clone();
        context.defines = self.defines.clone();
        context.dependencies = self.dependencies.clone();
        context.resources = self.resources.clone();
        context
    }

    /// The static variable `name` declared by `class_name`, with the class's
    /// qualified name.
    pub fn find_static_var(&self, class_name: &str, name: &str) -> Option<(String, Arc<Expr>)> {
        let enum_value = self.definition(class_name).and_then(|definition| {
            definition
                .fields
                .iter()
                .find(|field| field.is_enum_value && field.name == name)
                .map(|field| (definition.qualified_name.clone(), field.init_expr.clone()))
        });
        let (qualified, init) = if let Some(value) = enum_value {
            value
        } else if let Some(class) = self.find_executable_class(class_name) {
            let var = class.static_vars.iter().find(|v| v.name == name)?;
            (class.qualified_name.clone(), var.init_expr.clone())
        } else {
            let definition = self.definition(class_name)?;
            let field = definition
                .fields
                .iter()
                .find(|field| field.is_static && field.name == name)?;
            (definition.qualified_name.clone(), field.init_expr.clone())
        };
        let init = init.unwrap_or_else(|| {
            Arc::new(Expr {
                kind: parser::ExprKind::Null,
                span: parser::Span::default(),
            })
        });
        Some((qualified, init))
    }

    /// Every macro-time static's current value.
    pub fn statics_snapshot(&self) -> BTreeMap<String, super::value::MacroValue> {
        self.statics.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Put every macro-time static back to `snapshot`.
    pub fn restore_statics(&self, snapshot: BTreeMap<String, super::value::MacroValue>) {
        if let Ok(mut statics) = self.statics.lock() {
            *statics = snapshot;
        }
    }

    pub fn static_value(&self, key: &str) -> Option<super::value::MacroValue> {
        let value = self.statics.lock().ok()?.get(key).cloned();
        if super::transaction::running() && super::parallel::in_speculation() {
            super::transaction::note_static(key, &value);
        }
        value
    }

    pub fn set_static(&self, key: String, value: super::value::MacroValue) {
        if super::parallel::refuse() {
            return;
        }
        if let Ok(mut statics) = self.statics.lock() {
            statics.insert(key, value);
        }
    }

    fn class_metadata_key(&self, owner: &str) -> String {
        let owner = self
            .find_class(owner)
            .map_or(owner, |class| class.qualified_name.as_str());
        format!("<metadata>{owner}")
    }

    pub(crate) fn metadata_overlay(&self, owner: &str) -> Option<super::value::MacroValue> {
        self.static_value(&self.class_metadata_key(owner))
    }

    pub(crate) fn set_metadata_overlay(&self, owner: &str, value: super::value::MacroValue) {
        self.set_static(self.class_metadata_key(owner), value);
    }

    pub(crate) fn modified_class_metadata(
        &self,
        owner: &str,
        span: parser::Span,
    ) -> Option<Vec<Metadata>> {
        let super::value::MacroValue::Array(entries) = self.metadata_overlay(owner)? else {
            return None;
        };
        Some(
            entries
                .read()
                .iter()
                .map(|entry| {
                    let at = entry
                        .as_object()
                        .and_then(|entry| {
                            entry.get("pos").and_then(super::context_api::position_span)
                        })
                        .unwrap_or(span);
                    super::expr_adt::metadata_of(entry, at)
                })
                .collect(),
        )
    }

    /// Register all classes from a single HaxeFile.
    pub fn register_file(&mut self, file: &HaxeFile) {
        crate::cooperative::poll();
        self.runtime_short_names.take();
        let mut locations = None;
        let mut file_imports = super::interpreter::build_file_import_map(file);
        let package_prefix = match &file.package {
            Some(pkg) if !pkg.path.is_empty() => format!("{}.", pkg.path.join(".")),
            _ => String::new(),
        };

        let module_name = std::path::Path::new(&file.filename)
            .file_stem()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        for declaration in &file.declarations {
            let name = match declaration {
                TypeDeclaration::Class(c) => &c.name,
                TypeDeclaration::Interface(c) => &c.name,
                TypeDeclaration::Abstract(c) => &c.name,
                TypeDeclaration::Enum(c) => &c.name,
                TypeDeclaration::Typedef(c) => &c.name,
                _ => continue,
            };
            file_imports.insert(name.clone(), format!("{package_prefix}{name}"));
        }
        let members = file
            .declarations
            .iter()
            .filter_map(|declaration| match declaration {
                TypeDeclaration::Class(class) => Some(format!("{package_prefix}{}", class.name)),
                TypeDeclaration::Abstract(class) => Some(format!("{package_prefix}{}", class.name)),
                TypeDeclaration::Typedef(alias) => match &alias.type_def {
                    parser::Type::Path { path, .. } => Some(
                        path.package
                            .iter()
                            .chain(std::iter::once(&path.name))
                            .chain(path.sub.iter())
                            .cloned()
                            .collect::<Vec<_>>()
                            .join("."),
                    ),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        self.using_members
            .insert(format!("{package_prefix}{module_name}"), members);
        let file_imports = Arc::new(file_imports);
        for decl in &file.declarations {
            crate::cooperative::checkpoint();
            let (name, access, metadata, fields, is_abstract, is_enum_abstract) = match decl {
                TypeDeclaration::Class(c) => (
                    &c.name,
                    c.access,
                    &c.meta,
                    c.fields.as_slice(),
                    false,
                    false,
                ),
                TypeDeclaration::Interface(c) => (
                    &c.name,
                    c.access,
                    &c.meta,
                    c.fields.as_slice(),
                    false,
                    false,
                ),
                TypeDeclaration::Abstract(a) => (
                    &a.name,
                    a.access,
                    &a.meta,
                    a.fields.as_slice(),
                    true,
                    a.is_enum_abstract,
                ),
                TypeDeclaration::Typedef(t) => (&t.name, t.access, &t.meta, &[][..], false, false),
                TypeDeclaration::Enum(e) => (&e.name, e.access, &e.meta, &[][..], false, false),
                _ => continue,
            };
            let underlying = match decl {
                TypeDeclaration::Abstract(a) => match &a.underlying {
                    Some(parser::Type::Path { path, .. }) => Some(path.name.as_str()),
                    _ => None,
                },
                _ => None,
            };
            let mut next_value: i64 = 0;
            // A parent named in the file: imported, else of this package.
            let qualify = |t: &parser::Type| -> Option<String> {
                let parser::Type::Path { path, .. } = t else {
                    return None;
                };
                let mut parts = path.package.clone();
                parts.push(path.name.clone());
                parts.extend(path.sub.clone());
                let name = parts.join(".");
                Some(if path.package.is_empty() {
                    file_imports
                        .get(&name)
                        .cloned()
                        .unwrap_or_else(|| format!("{package_prefix}{name}"))
                } else {
                    name
                })
            };
            let (super_class, interfaces) = match decl {
                TypeDeclaration::Class(c) => (
                    c.extends.iter().find_map(&qualify),
                    c.implements.iter().filter_map(&qualify).collect(),
                ),
                TypeDeclaration::Interface(c) => {
                    (None, c.extends.iter().filter_map(&qualify).collect())
                }
                _ => (None, Vec::new()),
            };
            let parameter_names = |params: &[parser::TypeParam]| -> Vec<String> {
                params.iter().map(|param| param.name.clone()).collect()
            };
            let type_params = match decl {
                TypeDeclaration::Class(c) => parameter_names(&c.type_params),
                TypeDeclaration::Interface(c) => parameter_names(&c.type_params),
                TypeDeclaration::Enum(c) => parameter_names(&c.type_params),
                TypeDeclaration::Abstract(c) => parameter_names(&c.type_params),
                TypeDeclaration::Typedef(c) => parameter_names(&c.type_params),
                _ => Vec::new(),
            };
            let definition = Arc::new(TypeDefinition {
                is_interface: matches!(decl, TypeDeclaration::Interface(_)),
                super_class,
                interfaces,
                type_params,
                source_file: file.filename.clone(),
                qualified_name: format!("{package_prefix}{name}"),
                runtime_class: matches!(
                    decl,
                    TypeDeclaration::Class(_) | TypeDeclaration::Interface(_)
                ),
                parents: {
                    let types: Vec<&parser::Type> = match decl {
                        TypeDeclaration::Class(c) => {
                            c.extends.iter().chain(&c.implements).collect()
                        }
                        TypeDeclaration::Interface(c) => c.extends.iter().collect(),
                        _ => Vec::new(),
                    };
                    types.into_iter().filter_map(&qualify).collect()
                },
                module: format!("{package_prefix}{module_name}"),
                metadata: metadata.clone(),
                is_abstract,
                is_enum_abstract,
                constructors: match decl {
                    TypeDeclaration::Enum(declaration) => declaration
                        .constructors
                        .iter()
                        .map(|constructor| {
                            (
                                constructor.name.clone(),
                                (
                                    constructor.params.len(),
                                    constructor
                                        .params
                                        .iter()
                                        .filter(|param| {
                                            !param.optional && param.default_value.is_none()
                                        })
                                        .count(),
                                ),
                            )
                        })
                        .collect(),
                    _ => BTreeMap::new(),
                },
                constructor_order: match decl {
                    TypeDeclaration::Enum(declaration) => declaration
                        .constructors
                        .iter()
                        .map(|constructor| constructor.name.clone())
                        .collect(),
                    _ => Vec::new(),
                },
                constructor_params: match decl {
                    TypeDeclaration::Enum(declaration) => declaration
                        .constructors
                        .iter()
                        .map(|constructor| {
                            (
                                constructor.name.clone(),
                                constructor
                                    .params
                                    .iter()
                                    .map(|param| param.type_hint.clone())
                                    .collect(),
                            )
                        })
                        .collect(),
                    _ => BTreeMap::new(),
                },
                fields: fields
                    .iter()
                    .map(|field| {
                        let (name, is_enum_value) = match &field.kind {
                            ClassFieldKind::Function(f) => (&f.name, false),
                            ClassFieldKind::Var { name, .. }
                            | ClassFieldKind::Final { name, .. } => (
                                name,
                                is_enum_abstract && !field.modifiers.contains(&Modifier::Static),
                            ),
                            ClassFieldKind::Property { name, .. } => (name, false),
                        };
                        let mut init_expr = match &field.kind {
                            ClassFieldKind::Var { expr, .. }
                            | ClassFieldKind::Final { expr, .. }
                            | ClassFieldKind::Property { expr, .. } => expr.clone(),
                            _ => None,
                        };
                        if is_enum_value {
                            if let Some(Expr {
                                kind: parser::ExprKind::Int(value),
                                ..
                            }) = &init_expr
                            {
                                next_value = value.saturating_add(1);
                            } else if init_expr.is_none() {
                                let kind = match underlying {
                                    Some("Int") => Some(parser::ExprKind::Int(next_value)),
                                    Some("Float") => {
                                        Some(parser::ExprKind::Float(next_value as f64))
                                    }
                                    Some("String") => Some(parser::ExprKind::String(name.clone())),
                                    _ => None,
                                };
                                init_expr = kind.map(|kind| Expr {
                                    kind,
                                    span: field.span,
                                });
                                next_value = next_value.saturating_add(1);
                            }
                        }
                        FieldDefinition {
                            name: name.clone(),
                            span: field.span,
                            metadata: field.meta.clone(),
                            is_static: field.modifiers.contains(&Modifier::Static) || is_enum_value,
                            is_enum_value,
                            init_expr: init_expr.map(Arc::new),
                        }
                    })
                    .collect(),
            });
            let mut definition = definition;
            if self.registering_views
                && let Some(previous) = self.type_definitions.get(&definition.qualified_name)
                && let Some(fresh) = Arc::get_mut(&mut definition)
            {
                fresh.metadata = previous.metadata.clone();
            }
            if let Some(previous) = self.type_definitions.get(&definition.qualified_name) {
                for field in previous.fields.iter().filter(|field| field.is_enum_value) {
                    if let Some(owners) = self.enum_constants.get_mut(&field.name) {
                        owners.remove(&previous.qualified_name);
                    }
                }
                for name in previous.constructors.keys() {
                    if let Some(owners) = self.enum_constructors.get_mut(name) {
                        owners.remove(&previous.qualified_name);
                    }
                }
            }
            for field in definition.fields.iter().filter(|field| field.is_enum_value) {
                self.enum_constants
                    .get_mut_or_insert(&field.name, Default::default())
                    .insert(definition.qualified_name.clone());
            }
            for (name, &(arity, _)) in &definition.constructors {
                self.enum_constructors
                    .get_mut_or_insert(name, Default::default())
                    .insert(definition.qualified_name.clone(), arity);
            }
            self.type_definitions
                .insert(format!("{package_prefix}{name}"), definition.clone());
            let module_path = if access == Some(Access::Private) {
                format!("{package_prefix}_{module_name}.{name}")
            } else {
                format!("{package_prefix}{module_name}.{name}")
            };
            self.type_definitions.insert(module_path, definition);
        }

        for decl in &file.declarations {
            crate::cooperative::checkpoint();
            if let TypeDeclaration::Typedef(alias) = decl {
                self.aliases.insert(
                    format!("{package_prefix}{}", alias.name),
                    (alias.type_def.clone(), file_imports.clone()),
                );
            }
            let (class, abstract_decl) = match decl {
                TypeDeclaration::Class(class) => (std::borrow::Cow::Borrowed(class), None),
                TypeDeclaration::Abstract(decl) => (
                    std::borrow::Cow::Owned(parser::ClassDecl {
                        name: decl.name.clone(),
                        fields: decl.fields.clone(),
                        meta: decl.meta.clone(),
                        access: decl.access,
                        modifiers: decl.modifiers.clone(),
                        type_params: decl.type_params.clone(),
                        extends: None,
                        implements: vec![],
                        span: decl.span,
                        is_abstract: false,
                    }),
                    Some(Arc::new(decl.clone())),
                ),
                _ => continue,
            };
            {
                let qualified_name = format!("{}{}", package_prefix, class.name);
                if class
                    .meta
                    .iter()
                    .any(|m| m.name.trim_start_matches(':') == "genericBuild")
                {
                    self.generic_builds.insert(
                        qualified_name.clone(),
                        Arc::new(GenericBuildInfo {
                            class: class.as_ref().clone(),
                            pack: file
                                .package
                                .as_ref()
                                .map(|p| p.path.clone())
                                .unwrap_or_default(),
                            module: module_name.to_string(),
                            imports: super::interpreter::build_file_import_map(file),
                        }),
                    );
                }
                let mut info = ClassInfo {
                    source_file: file.filename.clone(),
                    name: class.name.clone(),
                    qualified_name: qualified_name.clone(),
                    constructor: None,
                    static_methods: BTreeMap::new(),
                    instance_methods: BTreeMap::new(),
                    instance_vars: Vec::new(),
                    static_vars: Vec::new(),
                    imports: file_imports.clone(),
                    parent: class.extends.as_ref().and_then(|ty| match ty {
                        parser::Type::Path { path, .. } => Some(if path.package.is_empty() {
                            file_imports
                                .get(&path.name)
                                .cloned()
                                .unwrap_or_else(|| format!("{package_prefix}{}", path.name))
                        } else {
                            path.package
                                .iter()
                                .chain(std::iter::once(&path.name))
                                .cloned()
                                .collect::<Vec<_>>()
                                .join(".")
                        }),
                        _ => None,
                    }),
                    abstract_decl,
                    field_types: class
                        .fields
                        .iter()
                        .filter_map(|field| match &field.kind {
                            ClassFieldKind::Var {
                                name,
                                type_hint: Some(ty),
                                ..
                            }
                            | ClassFieldKind::Final {
                                name,
                                type_hint: Some(ty),
                                ..
                            }
                            | ClassFieldKind::Property {
                                name,
                                type_hint: Some(ty),
                                ..
                            } => Some((name.clone(), ty.clone())),
                            _ => None,
                        })
                        .collect(),
                    getters: class
                        .fields
                        .iter()
                        .filter_map(|field| match &field.kind {
                            ClassFieldKind::Property {
                                name,
                                getter: parser::PropertyAccess::Custom(access),
                                ..
                            } if access == "get" => Some(name.clone()),
                            _ => None,
                        })
                        .collect(),
                    method_signatures: class
                        .fields
                        .iter()
                        .filter_map(|field| {
                            let ClassFieldKind::Function(function) = &field.kind else {
                                return None;
                            };
                            let signature = parser::Function {
                                name: function.name.clone(),
                                type_params: function.type_params.clone(),
                                params: function.params.clone(),
                                return_type: function.return_type.clone(),
                                body: None,
                                span: function.span,
                            };
                            Some((
                                function.name.clone(),
                                MethodSignature {
                                    function: signature,
                                    is_static: field.modifiers.contains(&Modifier::Static),
                                    is_extern: field.modifiers.contains(&Modifier::Extern),
                                },
                            ))
                        })
                        .collect(),
                    source_view: None,
                };

                // A field's value is held once, shared with the declaration
                // registered above.
                let declared = self.type_definitions.get(&qualified_name);
                let value = |index: usize, field: &parser::ClassField, expr: &Expr| {
                    declared
                        .and_then(|definition| definition.fields.get(index))
                        .filter(|held| held.span == field.span)
                        .and_then(|held| held.init_expr.clone())
                        .unwrap_or_else(|| Arc::new(expr.clone()))
                };
                for (index, field) in class.fields.iter().enumerate() {
                    crate::cooperative::checkpoint();
                    let is_static = field.modifiers.contains(&Modifier::Static);
                    let is_macro = field.modifiers.contains(&Modifier::Macro);

                    match &field.kind {
                        ClassFieldKind::Function(func) => {
                            // Skip macro functions — they're handled by MacroRegistry
                            if is_macro {
                                continue;
                            }

                            let body = match &func.body {
                                Some(body) => Arc::clone(body),
                                None => continue, // No body = extern/abstract, skip
                            };

                            let method = MethodInfo {
                                name: func.name.clone(),
                                params: func.params.clone(),
                                body,
                                is_static,
                                is_inline: field.modifiers.contains(&Modifier::Inline),
                                return_type: func.return_type.clone(),
                                owner: qualified_name.clone(),
                                location: locations
                                    .get_or_insert_with(|| {
                                        super::errors::SourceLocations::new(file.input.as_deref())
                                    })
                                    .location(func.span),
                            };

                            if func.name == "new" {
                                info.constructor = Some(method);
                            } else if is_static {
                                info.static_methods.insert(func.name.clone(), method);
                            } else {
                                info.instance_methods.insert(func.name.clone(), method);
                            }
                        }
                        ClassFieldKind::Var { name, expr, .. }
                        | ClassFieldKind::Property { name, expr, .. } => {
                            let init = expr.as_ref().map(|e| value(index, field, e));
                            let var_info = FieldVarInfo {
                                name: name.clone(),
                                init_expr: init,
                                is_static,
                            };
                            if is_static {
                                info.static_vars.push(var_info);
                            } else {
                                info.instance_vars.push(var_info);
                            }
                        }
                        ClassFieldKind::Final { name, expr, .. } => {
                            let init = expr.as_ref().map(|e| value(index, field, e));
                            let var_info = FieldVarInfo {
                                name: name.clone(),
                                init_expr: init,
                                is_static,
                            };
                            if is_static {
                                info.static_vars.push(var_info);
                            } else {
                                info.instance_vars.push(var_info);
                            }
                        }
                    }
                }

                // Update short name index (only if unambiguous)
                if !self.short_name_index.contains_key(&class.name) {
                    self.short_name_index
                        .insert(class.name.clone(), qualified_name.clone());
                }

                self.classes.insert(qualified_name, Arc::new(info));
            }
        }
    }

    pub(crate) fn generic_build(&self, name: &str) -> Option<Arc<GenericBuildInfo>> {
        let class = self.find_class(name)?;
        self.generic_builds.get(&class.qualified_name).cloned()
    }

    pub(crate) fn has_generic_builds(&self) -> bool {
        !self.generic_builds.is_empty()
    }

    pub fn enrich_type_view(&self, view: super::value::MacroValue) -> super::value::MacroValue {
        self.enrich_typed_view(view, None)
    }

    /// Runtime imports retain source declarations only when reflection requests them.
    /// The `@:build` calls that `@:autoBuild` on `parents` and on their
    /// ancestors carries, each with the type that declares it. Names are
    /// qualified; a type declared in another module is read from the class path.
    pub(crate) fn inherited_auto_builds(
        &self,
        parents: &[String],
    ) -> Vec<(String, parser::Metadata)> {
        let mut found = Vec::new();
        let mut pending = parents.to_vec();
        let mut seen = std::collections::BTreeSet::new();
        while let Some(name) = pending.pop() {
            if !seen.insert(name.clone()) {
                continue;
            }
            let Some(definition) = self.reflected_definition(&name, &name).or_else(|| {
                let (module, sub) = name.rsplit_once('.')?;
                let qualified = self.module_type(module, sub)?;
                self.reflected_definition(&qualified, module)
            }) else {
                continue;
            };
            for meta in &definition.metadata {
                if meta.name != "autoBuild" && meta.name != ":autoBuild" {
                    continue;
                }
                // A bare `@:autoBuild` propagates the type's own `@:build`.
                let build = if meta.params.is_empty() {
                    match definition
                        .metadata
                        .iter()
                        .find(|b| b.name == "build" || b.name == ":build")
                    {
                        Some(build) => build.clone(),
                        None => continue,
                    }
                } else {
                    parser::Metadata {
                        name: "build".to_string(),
                        params: meta.params.clone(),
                        span: meta.span,
                        compile_time: true,
                    }
                };
                found.push((definition.qualified_name.clone(), build));
            }
            pending.extend(definition.parents.iter().cloned());
        }
        found
    }

    /// The qualified name of type `name` that module `module` (`pack.Mod`)
    /// declares, reading the module from the class path when needed.
    pub(crate) fn module_type(&self, module: &str, name: &str) -> Option<String> {
        let qualified = match module.rsplit_once('.') {
            Some((pack, _)) => format!("{pack}.{name}"),
            None => name.to_string(),
        };
        let definition = self.reflected_definition(&qualified, module)?;
        (definition.module == module).then(|| definition.qualified_name.clone())
    }

    fn reflected_definition(&self, name: &str, module: &str) -> Option<Arc<TypeDefinition>> {
        if let Some(definition) = self.definition(name) {
            return Some(definition.clone());
        }
        if let Some(definition) = self.reflected_definitions.lock().unwrap().by_name.get(name) {
            return definition.clone();
        }
        if self.missing_modules.lock().unwrap().contains(module) {
            return None;
        }
        let relative = format!("{}.hx", module.replace('.', "/"));
        let source = self.class_paths.iter().find_map(|root| {
            let path = root.join(&relative);
            // A path that is not there has no links to follow.
            let path = if path.exists() {
                path.canonicalize().unwrap_or(path)
            } else {
                path
            };
            let source = self
                .source_overrides
                .get(&path)
                .cloned()
                .or_else(|| std::fs::read_to_string(&path).ok())?;
            self.dependencies.register_source(&path);
            Some((path, source))
        });
        let module_found = source.is_some();
        if !module_found {
            self.missing_modules
                .lock()
                .unwrap()
                .insert(module.to_string());
        }
        let definition = source.and_then(|(path, source)| {
            let mut config = self
                .reflection_config
                .as_ref()
                .map(|(project, stdlib, paths)| {
                    if paths.iter().any(|root| path.starts_with(root)) {
                        stdlib.clone()
                    } else {
                        project.clone()
                    }
                })
                .unwrap_or_else(|| parser::preprocessor::PreprocessorConfig {
                    defines: self
                        .defines
                        .keys()
                        .filter(|name| name.as_str() != "macro")
                        .cloned()
                        .collect(),
                    values: self.defines.clone(),
                });
            config.defines.remove("macro");
            config.values.remove("macro");
            let file = parser::haxe_parser::parse_haxe_file_with_config(
                &path.to_string_lossy(),
                &source,
                true,
                true,
                &config,
            )
            .ok()?;
            let mut declarations = ClassRegistry::new();
            declarations.register_file(&file);
            let definition = declarations.type_definitions.get(name).cloned();
            let mut reflected = self.reflected_definitions.lock().unwrap();
            for (name, definition) in declarations.type_definitions.iter() {
                reflected.insert(name.clone(), Some(Arc::clone(definition)));
            }
            definition
        });
        // No module file under this name is no answer: the type may be a
        // sub-type of another module.
        if module_found || definition.is_some() {
            self.reflected_definitions
                .lock()
                .unwrap()
                .insert(name.to_string(), definition.clone());
        }
        definition
    }

    pub fn enrich_typed_view(
        &self,
        view: super::value::MacroValue,
        declared_type: Option<crate::tast::TypeId>,
    ) -> super::value::MacroValue {
        self.enrich(view, declared_type, false, &mut |_, _| None)
    }

    /// `enrich_typed_view` for a macro's `Type.get()`: `fields` and `statics`
    /// are built by the first `get()` on each, in `members_of`. The typer's
    /// own entries for them come from `typed_members`.
    pub fn enrich_class_view(
        &self,
        view: super::value::MacroValue,
        declared_type: crate::tast::TypeId,
        typed_members: TypedMembers,
    ) -> super::value::MacroValue {
        self.enrich(view, Some(declared_type), true, typed_members)
    }

    fn enrich(
        &self,
        view: super::value::MacroValue,
        declared_type: Option<crate::tast::TypeId>,
        on_demand: bool,
        typed_members: TypedMembers,
    ) -> super::value::MacroValue {
        use super::value::MacroValue as V;
        let V::Object(shared) = &view else {
            return view;
        };
        let fields = shared.read();
        let Some(name) = fields.get("name").and_then(V::as_string) else {
            return view;
        };
        let mut path = match fields.get("pack") {
            Some(V::Array(pack)) => pack
                .read()
                .iter()
                .map(V::to_display_string)
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        };
        path.push(name.to_string());
        let module = fields.get("module").and_then(V::as_string).unwrap_or("");
        let Some(definition) = self.reflected_definition(&path.join("."), module) else {
            return view;
        };
        // The enriched view is a new object; the reflected one is left as it is.
        let private = matches!(fields.get("isPrivate"), Some(V::Bool(true)));
        let mut view = fields.as_ref().clone();
        view.insert(
            "module".to_string(),
            V::String(Arc::from(definition.module.as_str())),
        );
        // A private type's `pack` keeps its `_Module` segment.
        if !private {
            view.insert(
                "pack".to_string(),
                V::array(
                    definition
                        .module
                        .rsplit_once('.')
                        .map_or("", |(pack, _)| pack)
                        .split('.')
                        .filter(|part| !part.is_empty())
                        .map(V::from_str)
                        .collect(),
                ),
            );
        }
        let mut metadata = metadata_entries(&definition.metadata);
        if let Some(V::Object(meta)) = view.get("meta")
            && let Some(V::Array(entries)) = meta.read().get("__meta__")
        {
            for entry in entries.read().iter() {
                let name = match entry {
                    V::Object(entry) => entry.read().get("name").cloned(),
                    _ => None,
                };
                if !metadata.iter().any(|candidate| matches!(candidate, V::Object(candidate) if candidate.read().get("name") == name.as_ref())) {
                    metadata.push(entry.clone());
                }
            }
        }
        if definition.is_enum_abstract {
            metadata.push(metadata_entry(":enum"));
        }
        if let Some(V::Array(changed)) = self.metadata_overlay(&definition.qualified_name) {
            metadata = changed.read().as_ref().clone();
        }
        let access = metadata_access(metadata);
        if let V::Object(access) = &access {
            access.write(|access| {
                access.insert(
                    "__meta_owner__".into(),
                    V::from_str(&definition.qualified_name),
                )
            });
        }
        view.insert("meta".to_string(), access);
        // A typed view's own entries carry type parameters; these fill a view
        // that has none.
        if matches!(view.get("isInterface"), None | Some(V::Null)) {
            view.insert("isInterface".to_string(), V::Bool(definition.is_interface));
        }
        // Each declared parameter is a type of its own kind.
        if matches!(view.get("params"), None | Some(V::Null)) {
            let params = definition
                .type_params
                .iter()
                .map(|name| type_parameter(name))
                .collect();
            view.insert("params".to_string(), V::array(params));
        }
        // Each parent is its own class type, reached through `t.get()`.
        let parent = |qualified: &str| {
            let (pack, name) = qualified.rsplit_once('.').unwrap_or(("", qualified));
            let bare = V::object(ObjectFields::from([
                ("name".to_string(), V::from_str(name)),
                (
                    "pack".to_string(),
                    V::array(
                        pack.split('.')
                            .filter(|part| !part.is_empty())
                            .map(V::from_str)
                            .collect(),
                    ),
                ),
            ]));
            V::object(ObjectFields::from([
                (
                    "t".to_string(),
                    reference(self.enrich_typed_view(bare, None)),
                ),
                ("params".to_string(), V::array(Vec::new())),
            ]))
        };
        if matches!(view.get("superClass"), None | Some(V::Null)) {
            let super_class = definition.super_class.as_deref().map_or(V::Null, &parent);
            view.insert("superClass".to_string(), super_class);
        }
        // Haxe lists them last declared first.
        if matches!(view.get("interfaces"), None | Some(V::Null)) {
            let interfaces = definition
                .interfaces
                .iter()
                .rev()
                .map(|i| parent(i))
                .collect();
            view.insert("interfaces".to_string(), V::array(interfaces));
        }
        let mut implementation_fields = Vec::new();
        for (key, is_static) in [("fields", false), ("statics", true)] {
            // The typer's entries: a list, or the type to ask for one.
            let (typed, deferred) = match view.get(key) {
                Some(V::Object(reference)) => {
                    let reference = reference.read();
                    match (reference.get("__ref__"), reference.get("__members__")) {
                        (Some(V::Array(fields)), _) => (Some(fields.clone()), None),
                        (_, Some(V::Enum(_, _, payload))) => match payload.first() {
                            Some(V::Type(id)) => (None, Some(*id)),
                            _ => (None, None),
                        },
                        _ => (None, None),
                    }
                }
                _ => (None, None),
            };
            let has_members = definition.fields.iter().any(|f| f.is_static == is_static)
                || deferred.is_some()
                || typed
                    .as_ref()
                    .is_some_and(|typed| typed.with(|t| !t.is_empty()));
            // An abstract's `impl` is made from these entries, so they are built now.
            if on_demand && has_members && !definition.is_abstract {
                let pending = V::Enum(
                    Arc::from("Members"),
                    Arc::from("OnDemand"),
                    Arc::new(vec![
                        V::from_str(&path.join(".")),
                        V::from_str(module),
                        V::Bool(is_static),
                        typed.map_or(V::Null, V::Array),
                        declared_type.map_or(V::Null, V::Type),
                        deferred.map_or(V::Null, V::Type),
                    ]),
                );
                view.insert(
                    key.to_string(),
                    V::object(ObjectFields::from([("__members__".to_string(), pending)])),
                );
                continue;
            }
            // The typer that made the view is still installed.
            let typed_fields = match (typed, deferred) {
                (Some(typed), _) => typed.read().as_ref().clone(),
                (None, Some(id)) => typed_members(id, is_static).unwrap_or_default(),
                (None, None) => Vec::new(),
            };
            let (fields, implementation) =
                self.member_entries(&definition, is_static, typed_fields, declared_type);
            implementation_fields.extend(implementation);
            view.insert(key.to_string(), reference(V::array(fields)));
        }
        if definition.is_abstract {
            let mut implementation = view.clone();
            implementation.insert(
                "statics".to_string(),
                reference(V::array(implementation_fields)),
            );
            implementation.insert("fields".to_string(), reference(V::array(Vec::new())));
            view.insert("impl".to_string(), reference(V::object(implementation)));
        }
        V::object(view)
    }

    /// The list a view's `fields` or `statics` reference stands for. A view
    /// made by `enrich_class_view` builds it here, on the first call, and the
    /// reference keeps it. `None` when its type, or the typer's entries for
    /// it, are no longer known.
    pub fn members_of(
        &self,
        reference: &super::value::Shared<ObjectFields>,
        typed_members: TypedMembers,
    ) -> Option<super::value::MacroValue> {
        use super::value::MacroValue as V;
        let pending = reference.read().get("__members__").cloned();
        let Some(V::Enum(_, variant, payload)) = pending else {
            return reference.read().get("__ref__").cloned();
        };
        if &*variant == "Typed" {
            return typed_members_of(reference, typed_members);
        }
        let [
            V::String(path),
            V::String(module),
            V::Bool(is_static),
            typed,
            declared,
            deferred,
        ] = &payload[..]
        else {
            return None;
        };
        let definition = self.reflected_definition(path, module)?;
        let typed_fields = match (typed, deferred) {
            (V::Array(typed), _) => typed.read().as_ref().clone(),
            (_, V::Type(id)) => typed_members(*id, *is_static)?,
            _ => Vec::new(),
        };
        let declared_type = match declared {
            V::Type(id) => Some(*id),
            _ => None,
        };
        let (fields, _) = self.member_entries(&definition, *is_static, typed_fields, declared_type);
        Some(keep_members(reference, V::array(fields)))
    }

    /// The `fields` (or `statics`) of `definition` as macro values: each
    /// declared one over the typer's entry of its name, then the typer's other
    /// entries. The second list is the entries an abstract's `impl` holds.
    fn member_entries(
        &self,
        definition: &TypeDefinition,
        is_static: bool,
        typed_fields: Vec<super::value::MacroValue>,
        declared_type: Option<crate::tast::TypeId>,
    ) -> (Vec<super::value::MacroValue>, Vec<super::value::MacroValue>) {
        use super::value::MacroValue as V;
        use rustc_hash::{FxHashMap, FxHashSet};
        let typed_names: Vec<Option<String>> = typed_fields
            .iter()
            .map(|entry| match entry {
                V::Object(entry) => entry
                    .read()
                    .get("name")
                    .and_then(V::as_string)
                    .map(str::to_string),
                _ => None,
            })
            .collect();
        let mut typed_by_name = FxHashMap::default();
        for (at, name) in typed_names.iter().enumerate() {
            if let (Some(name), V::Object(_)) = (name, &typed_fields[at]) {
                typed_by_name.entry(name.as_str()).or_insert(at);
            }
        }
        let mut declared_names = FxHashSet::default();
        let mut implementation_fields = Vec::new();
        let mut fields = Vec::new();
        for field in definition
            .fields
            .iter()
            .filter(|f| f.is_static == is_static)
        {
            declared_names.insert(field.name.as_str());
            let mut entry = typed_by_name
                .get(field.name.as_str())
                .and_then(|&at| match &typed_fields[at] {
                    V::Object(typed) => Some(typed.read().as_ref().clone()),
                    _ => None,
                })
                .unwrap_or_default();
            entry.insert(
                "name".to_string(),
                V::String(Arc::from(field.name.as_str())),
            );
            entry.insert(
                "pos".to_string(),
                V::Position(super::context_api::source_position(
                    &definition.source_file,
                    field.span,
                )),
            );
            entry.insert(
                "__field_expr__".to_string(),
                field
                    .init_expr
                    .as_ref()
                    .map(|expr| V::expr_shared(expr.clone()))
                    .unwrap_or(V::Null),
            );
            if field.is_enum_value {
                if let Some(ty) = declared_type {
                    entry.insert("type".to_string(), V::Type(ty));
                }
                entry.insert("__enum_value__".to_string(), V::Bool(true));
            }
            let mut metadata = metadata_entries(&field.metadata);
            if definition.is_abstract {
                metadata.push(metadata_entry(":impl"));
            }
            if field.is_enum_value {
                metadata.push(metadata_entry(":enum"));
            }
            entry.insert("meta".to_string(), metadata_access(metadata));
            let entry = V::object(entry);
            if definition.is_abstract {
                implementation_fields.push(entry.clone());
            }
            fields.push(entry);
        }
        for (entry, name) in typed_fields.into_iter().zip(&typed_names) {
            if name
                .as_deref()
                .is_some_and(|name| declared_names.contains(name))
            {
                continue;
            }
            if definition.is_abstract {
                implementation_fields.push(entry.clone());
            }
            fields.push(entry);
        }
        (fields, implementation_fields)
    }

    /// Register all classes from multiple HaxeFiles.
    pub fn register_files<'a>(&mut self, files: impl IntoIterator<Item = &'a HaxeFile>) {
        for file in files {
            self.register_file(file);
        }
    }

    /// Registers macro-context views of files whose ordinary parse is
    /// already registered.
    pub fn register_macro_views<'a>(&mut self, files: impl IntoIterator<Item = &'a HaxeFile>) {
        self.registering_views = true;
        self.register_files(files);
        self.registering_views = false;
    }

    pub(crate) fn enum_constant_owner(&self, name: &str) -> Option<String> {
        let Some(owners) = self.enum_constants.get(name) else {
            return self.snapshot.as_ref()?.enum_constant_owner(name);
        };
        (owners.len() == 1)
            .then(|| owners.first().cloned())
            .flatten()
    }

    /// An enum's constructor names in declaration order.
    pub(crate) fn enum_constructor_names(&self, owner: &str) -> Option<Vec<String>> {
        self.definition(owner)
            .cloned()
            .or_else(|| self.class_path_definition(owner))
            .map(|definition| definition.constructor_order.clone())
            .filter(|names| !names.is_empty())
    }

    /// A type no loaded file declares, read from the class path: `name` is a
    /// module's own type, or a sub-type of the module its prefix names.
    fn class_path_definition(&self, name: &str) -> Option<Arc<TypeDefinition>> {
        // A type already read under its module path answers to its own name.
        let cached = self.reflected_definitions.lock().unwrap().qualified(name);
        cached
            .or_else(|| self.reflected_definition(name, name))
            .or_else(|| {
                let (module, _) = name.rsplit_once('.')?;
                self.reflected_definition(name, module)
            })
    }

    pub(crate) fn enum_constructor_required(&self, owner: &str, name: &str) -> Option<usize> {
        self.definition(owner)?
            .constructors
            .get(name)
            .map(|(_, required)| *required)
    }

    pub(crate) fn enum_constructor(
        &self,
        owner: Option<&str>,
        name: &str,
    ) -> Option<(String, usize)> {
        if let Some(owner) = owner {
            let definition = self.definition(owner)?;
            return Some((
                definition.qualified_name.clone(),
                definition.constructors.get(name)?.0,
            ));
        }
        let Some(constructors) = self.enum_constructors.get(name) else {
            return self.snapshot.as_ref()?.enum_constructor(None, name);
        };
        (constructors.len() == 1)
            .then(|| {
                constructors
                    .first_key_value()
                    .map(|(name, &arity)| (name.clone(), arity))
            })
            .flatten()
    }

    /// A constructor `name` of an enum `module` declares, when exactly one does.
    /// Every enum of `module` that declares constructor `name`, with that
    /// constructor's declared parameter types.
    pub(crate) fn enum_constructors_in_module(
        &self,
        module: &str,
        name: &str,
    ) -> Vec<(String, Vec<Option<parser::Type>>)> {
        let Some(constructors) = self.enum_constructors.get(name) else {
            return self
                .snapshot
                .as_ref()
                .map(|snapshot| snapshot.enum_constructors_in_module(module, name))
                .unwrap_or_default();
        };
        constructors
            .keys()
            .filter_map(|owner| {
                let definition = self.definition(owner)?;
                (definition.module == module).then(|| {
                    (
                        owner.clone(),
                        definition
                            .constructor_params
                            .get(name)
                            .cloned()
                            .unwrap_or_default(),
                    )
                })
            })
            .collect()
    }

    pub(crate) fn enum_constructor_in_module(
        &self,
        module: &str,
        name: &str,
    ) -> Option<(String, usize)> {
        let Some(constructors) = self.enum_constructors.get(name) else {
            return self
                .snapshot
                .as_ref()?
                .enum_constructor_in_module(module, name);
        };
        let mut found = constructors.iter().filter(|(owner, _)| {
            self.definition(owner)
                .is_some_and(|definition| definition.module == module)
        });
        let (owner, &arity) = found.next()?;
        found.next().is_none().then(|| (owner.clone(), arity))
    }

    pub(crate) fn enum_constructor_in_scope(
        &self,
        scope: &str,
        name: &str,
    ) -> Option<(String, usize)> {
        if let Some(found) = self.enum_constructor(Some(scope), name) {
            return Some(found);
        }
        let Some(constructors) = self.enum_constructors.get(name) else {
            return self
                .snapshot
                .as_ref()?
                .enum_constructor_in_scope(scope, name);
        };
        let mut found = constructors.iter().filter(|(owner, _)| {
            owner
                .rsplit_once('.')
                .is_some_and(|(package, _)| package == scope)
                || self
                    .definition(owner)
                    .is_some_and(|definition| definition.module == scope)
        });
        let (owner, &arity) = found.next()?;
        found.next().is_none().then(|| (owner.clone(), arity))
    }

    /// Find a class by name (tries exact match, then short name index).
    /// Whether `name` is the main type of the module of the same path
    /// (`pack.Name` declared in `pack/Name.hx`), the type a bare name of
    /// the package reaches.
    pub(crate) fn is_module_type(&self, name: &str) -> bool {
        self.definition(name)
            .cloned()
            .or_else(|| self.class_path_definition(name))
            .is_some_and(|definition| definition.module == name)
    }

    /// Whether `name` (a type or module-qualified path) names a known type.
    pub(crate) fn has_type(&self, name: &str) -> bool {
        self.find_class(name).is_some()
            || self.find_alias(name).is_some()
            || self.definition(name).is_some()
            || self.class_path_definition(name).is_some()
    }

    pub fn find_class(&self, name: &str) -> Option<&ClassInfo> {
        if let Some(info) = self.classes.get(name) {
            return Some(info);
        }
        if let Some(qualified) = self.short_name_index.get(name) {
            return self.classes.get(qualified).map(|class| &**class);
        }
        if let Some(definition) = self.type_definitions.get(name) {
            let short_name = name.rsplit('.').next()?;
            let package = definition.module.rsplit_once('.').map(|(pack, _)| pack);
            let qualified = package
                .map(|pack| format!("{pack}.{short_name}"))
                .unwrap_or_else(|| short_name.to_string());
            if let Some(class) = self.classes.get(&qualified) {
                return Some(class);
            }
        }
        let snapshot = self.snapshot.as_ref()?;
        if name.contains('.') {
            snapshot.find_class(name)
        } else {
            snapshot.classes.get(name).map(|class| &**class)
        }
    }

    pub fn runtime_class_name(&self, name: &str) -> Option<&str> {
        if let Some(info) = self.find_class(name) {
            return Some(&info.qualified_name);
        }
        if let Some(info) = self
            .type_definitions
            .get(name)
            .filter(|d| d.has_runtime_value())
        {
            return Some(&info.qualified_name);
        }
        if !name.contains('.') {
            let names = self.runtime_short_names.get_or_init(|| {
                let mut names = BTreeMap::new();
                for definition in self
                    .type_definitions
                    .values()
                    .filter(|d| d.has_runtime_value())
                {
                    let short = definition.qualified_name.rsplit('.').next().unwrap();
                    names
                        .entry(short.to_string())
                        .and_modify(|current: &mut Option<String>| {
                            if current.as_deref() != Some(definition.qualified_name.as_str()) {
                                *current = None;
                            }
                        })
                        .or_insert_with(|| Some(definition.qualified_name.clone()));
                }
                names
            });
            if let Some(qualified) = names.get(name) {
                return qualified.as_deref();
            }
        }
        let snapshot = self.snapshot.as_ref()?;
        if name.contains('.') {
            snapshot.runtime_class_name(name)
        } else {
            snapshot
                .classes
                .get(name)
                .map(|class| class.qualified_name.as_str())
        }
    }

    pub fn is_subclass(&self, actual: &str, expected: &str) -> bool {
        let mut pending = vec![actual.to_string()];
        let mut seen = std::collections::BTreeSet::new();
        while let Some(name) = pending.pop() {
            if !seen.insert(name.clone()) {
                continue;
            }
            if name == expected {
                return true;
            }
            if let Some(definition) = self.definition(&name) {
                if definition.qualified_name == expected {
                    return true;
                }
                pending.extend(definition.parents.iter().cloned());
            }
        }
        false
    }

    /// `Context.getLocalClass().get()` for a class known only by its source:
    /// path, metadata and fields, each method's `expr()` a `TFunction` whose
    /// arguments carry their metadata. A class being built has no typed
    /// fields yet, so `building` leaves `fields` and `statics` empty.
    pub fn local_class_view(
        &self,
        qualified_name: &str,
        building: bool,
    ) -> Option<super::value::MacroValue> {
        use super::value::MacroValue as V;
        let info = self.find_class(qualified_name)?;
        let pack: Vec<V> = qualified_name
            .rsplit_once('.')
            .map(|(pack, _)| pack.split('.').map(|p| V::String(Arc::from(p))).collect())
            .unwrap_or_default();
        let base = ObjectFields::from([
            ("name".to_string(), V::String(Arc::from(info.name.as_str()))),
            ("pack".to_string(), V::array(pack.clone())),
        ]);
        let V::Object(view) = self.enrich_type_view(V::object(base)) else {
            return None;
        };
        view.write(|view| view.insert("pack".to_string(), V::array(pack)));
        if building {
            view.write(|view| {
                for key in ["fields", "statics"] {
                    view.insert(key.to_string(), reference(V::array(Vec::new())));
                }
            });
            return Some(V::Object(view));
        }
        for (key, methods) in [
            ("statics", &info.static_methods),
            ("fields", &info.instance_methods),
        ] {
            let Some(V::Object(reference)) = view.read().get(key).cloned() else {
                continue;
            };
            let Some(V::Array(fields)) = reference.read().get("__ref__").cloned() else {
                continue;
            };
            // Typed copies: the reflected field views are left as they are.
            let fields: Vec<V> = fields
                .read()
                .iter()
                .map(|value| {
                    let V::Object(field) = value else {
                        return value.clone();
                    };
                    let name = field.read().get("name").map(V::to_display_string);
                    let Some(method) = name.and_then(|n| methods.get(&n)) else {
                        return value.clone();
                    };
                    let field = field.copy();
                    field.write(|field| {
                        field.insert("__expr__".to_string(), typed_function(method))
                    });
                    V::Object(field)
                })
                .collect();
            let reference = reference.copy();
            reference.write(|reference| reference.insert("__ref__".to_string(), V::array(fields)));
            view.write(|view| view.insert(key.to_string(), V::Object(reference)));
        }
        Some(V::Object(view))
    }

    /// Find a static method on a class.
    pub fn find_static_method(&self, class_name: &str, method: &str) -> Option<&MethodInfo> {
        self.find_executable_class(class_name)
            .and_then(|c| c.static_methods.get(method))
    }

    /// Find a constructor on a class.
    pub fn find_constructor(&self, class_name: &str) -> Option<&MethodInfo> {
        self.find_executable_class(class_name)
            .and_then(|c| c.constructor.as_ref())
    }

    /// Find an instance method on a class.
    pub(super) fn parent_class(&self, class: &ClassInfo) -> Option<&ClassInfo> {
        let parent = class.parent.as_deref()?;
        if let Some(parent) = self.find_executable_class(parent) {
            return Some(parent);
        }
        let short = parent.rsplit('.').next()?;
        if let Some((mut package, _)) = class.qualified_name.rsplit_once('.') {
            while let Some((enclosing, _)) = package.rsplit_once('.') {
                if let Some(parent) = self.find_executable_class(&format!("{enclosing}.{short}")) {
                    return Some(parent);
                }
                package = enclosing;
            }
        }
        for imported in class
            .imports
            .get(super::interpreter::WILDCARD_OWNERS_KEY)
            .into_iter()
            .flat_map(|paths| paths.split('\n'))
        {
            if let Some(parent) = self.find_executable_class(&format!("{imported}.{short}")) {
                return Some(parent);
            }
        }
        None
    }

    /// Whether `field` of an instance of `class_name` reads through `get_<field>`.
    pub fn reads_through_getter(&self, class_name: &str, field: &str) -> bool {
        let Some(mut class) = self.find_executable_class(class_name) else {
            return false;
        };
        for _ in 0..128 {
            if class.getters.contains(field) {
                return true;
            }
            let Some(parent) = self.parent_class(class) else {
                return false;
            };
            class = parent;
        }
        false
    }

    pub fn find_instance_method(&self, class_name: &str, method: &str) -> Option<&MethodInfo> {
        let mut class = self.find_executable_class(class_name)?;
        for _ in 0..128 {
            if let Some(found) = class.instance_methods.get(method) {
                return Some(found);
            }
            class = self.parent_class(class)?;
        }
        None
    }

    /// The instance fields of the class `class_name` and its parents, when it
    /// is a class whose methods run on instances of it.
    pub fn instance_field_names(&self, class_name: &str) -> Option<BTreeSet<String>> {
        let mut class = self.find_executable_class(class_name)?;
        if class.abstract_decl.is_some() {
            return None;
        }
        let mut names = BTreeSet::new();
        for _ in 0..128 {
            names.extend(
                class
                    .instance_vars
                    .iter()
                    .filter(|field| !field.is_static)
                    .map(|field| field.name.clone()),
            );
            match self.parent_class(class) {
                Some(parent) => class = parent,
                None => break,
            }
        }
        Some(names)
    }

    /// Get the number of registered classes.
    pub fn class_count(&self) -> usize {
        self.iter_class_names().count()
    }

    /// Iterate over all registered class names.
    pub fn iter_class_names(&self) -> impl Iterator<Item = &str> {
        self.classes.keys().map(|s| s.as_str()).chain(
            self.snapshot
                .iter()
                .flat_map(|snapshot| snapshot.classes.keys())
                .filter(|name| !self.classes.contains_key(*name))
                .map(String::as_str),
        )
    }
}

fn reference(value: super::value::MacroValue) -> super::value::MacroValue {
    super::value::MacroValue::object(ObjectFields::from([("__ref__".to_string(), value)]))
}

/// A `TypeParameter`: its name and the `TInst` of a class of kind `KTypeParameter`.
fn type_parameter(name: &str) -> super::value::MacroValue {
    use super::value::MacroValue as V;
    let kind = V::Enum(
        Arc::from("ClassKind"),
        Arc::from("KTypeParameter"),
        Arc::new(vec![V::array(Vec::new())]),
    );
    let class = V::object(ObjectFields::from([
        ("name".to_string(), V::from_str(name)),
        ("pack".to_string(), V::array(Vec::new())),
        ("params".to_string(), V::array(Vec::new())),
        ("kind".to_string(), kind),
        ("isInterface".to_string(), V::Bool(false)),
    ]));
    let t = V::Enum(
        Arc::from("Type"),
        Arc::from("TInst"),
        Arc::new(vec![reference(class), V::array(Vec::new())]),
    );
    V::object(ObjectFields::from([
        ("name".to_string(), V::from_str(name)),
        ("t".to_string(), t),
        ("defaultType".to_string(), V::Null),
    ]))
}

fn metadata_entry(name: &str) -> super::value::MacroValue {
    use super::value::MacroValue as V;
    V::object(ObjectFields::from([
        ("name".to_string(), V::String(Arc::from(name))),
        ("params".to_string(), V::array(Vec::new())),
    ]))
}

/// The typer's entries for a class view's `fields` (or `statics`) of a type,
/// given its id and whether the members are static.
pub type TypedMembers<'a> =
    &'a mut dyn FnMut(crate::tast::TypeId, bool) -> Option<Vec<super::value::MacroValue>>;

/// Makes `list` what a members reference holds from now on.
fn keep_members(
    reference: &super::value::Shared<ObjectFields>,
    list: super::value::MacroValue,
) -> super::value::MacroValue {
    reference.write(|reference| {
        reference.remove("__members__");
        reference.insert("__ref__".to_string(), list.clone());
    });
    list
}

/// The list of a members reference the typer left for a macro's first read:
/// the typer's entries as they are. `None` when the typer is no longer there.
pub fn typed_members_of(
    reference: &super::value::Shared<ObjectFields>,
    typed_members: TypedMembers,
) -> Option<super::value::MacroValue> {
    use super::value::MacroValue as V;
    let pending = reference.read().get("__members__").cloned();
    let Some(V::Enum(_, _, payload)) = pending else {
        return reference.read().get("__ref__").cloned();
    };
    let [V::Type(id), V::Bool(is_static)] = &payload[..] else {
        return None;
    };
    Some(keep_members(
        reference,
        V::array(typed_members(*id, *is_static)?),
    ))
}

fn metadata_entries(metadata: &[Metadata]) -> Vec<super::value::MacroValue> {
    use super::value::MacroValue as V;
    metadata
        .iter()
        .map(|m| {
            let name = if m.compile_time {
                format!(":{}", m.name.trim_start_matches(':'))
            } else {
                m.name.clone()
            };
            V::object(ObjectFields::from([
                ("name".to_string(), V::String(Arc::from(name))),
                (
                    "params".to_string(),
                    V::array(m.params.iter().map(|p| V::expr(p.clone())).collect()),
                ),
                (
                    "pos".to_string(),
                    V::Position(super::ast_bridge::span_to_location(m.span)),
                ),
            ]))
        })
        .collect()
}

/// A method's `ClassField.expr()`: a `TypedExpr` over `TFunction`. Only the
/// arguments are filled, each a `TVar` with its name and metadata.
fn typed_function(method: &MethodInfo) -> super::value::MacroValue {
    use super::value::MacroValue as V;
    let object = |entries: Vec<(&str, V)>| {
        V::object(
            entries
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
        )
    };
    let args = method
        .params
        .iter()
        .enumerate()
        .map(|(id, param)| {
            let var = object(vec![
                ("id", V::Int(id as i64)),
                ("name", V::String(Arc::from(param.name.as_str()))),
                ("meta", metadata_access(metadata_entries(&param.meta))),
                ("capture", V::Bool(false)),
                ("t", V::Null),
                ("extra", V::Null),
            ]);
            object(vec![("v", var), ("value", V::Null)])
        })
        .collect();
    let function = object(vec![
        ("args", V::array(args)),
        ("t", V::Null),
        ("expr", V::Null),
    ]);
    object(vec![
        (
            "expr",
            V::Enum(
                Arc::from("TypedExprDef"),
                Arc::from("TFunction"),
                Arc::new(vec![function]),
            ),
        ),
        ("t", V::Null),
        ("pos", V::Null),
    ])
}

fn metadata_access(entries: Vec<super::value::MacroValue>) -> super::value::MacroValue {
    use super::value::MacroValue as V;
    V::object(ObjectFields::from([(
        "__meta__".to_string(),
        V::array(entries),
    )]))
}

#[cfg(test)]
mod lookup_tests {
    use super::*;

    fn shape_view() -> crate::macro_system::value::MacroValue {
        use crate::macro_system::value::MacroValue as V;
        V::object(ObjectFields::from([
            ("name".to_string(), V::from_str("Shape")),
            ("pack".to_string(), V::array(vec![V::from_str("alpha")])),
            ("module".to_string(), V::from_str("alpha.Shape")),
        ]))
    }

    fn member_names(list: &crate::macro_system::value::MacroValue) -> Vec<String> {
        use crate::macro_system::value::MacroValue as V;
        let V::Array(list) = list else {
            panic!("a member list is an array")
        };
        list.read()
            .iter()
            .map(|entry| match entry {
                V::Object(entry) => entry
                    .read()
                    .get("name")
                    .map(V::to_display_string)
                    .unwrap_or_default(),
                _ => String::new(),
            })
            .collect()
    }

    #[test]
    fn a_class_views_members_are_built_by_their_first_get() {
        use crate::macro_system::value::MacroValue as V;
        let mut registry = ClassRegistry::new();
        let file = parser::parse_haxe_file(
            "alpha/Shape.hx",
            "package alpha; class Shape { public var width:Int; public static var count:Int = 0; public function area():Int { return 0; } }",
            false,
        )
        .unwrap();
        registry.register_file(&file);
        let id = crate::tast::TypeId::from_raw(7);
        let V::Object(eager) = registry.enrich_typed_view(shape_view(), Some(id)) else {
            panic!("an enriched view is an object")
        };
        let V::Object(lazy) = registry.enrich_class_view(shape_view(), id, &mut |_, _| None) else {
            panic!("an enriched view is an object")
        };
        for key in ["fields", "statics"] {
            let reference = |view: &crate::macro_system::value::Shared<ObjectFields>| {
                let Some(V::Object(reference)) = view.read().get(key).cloned() else {
                    panic!("a class view has {key}")
                };
                reference
            };
            let (eager, lazy) = (reference(&eager), reference(&lazy));
            assert!(lazy.read().contains_key("__members__"));
            assert!(!lazy.read().contains_key("__ref__"));
            let built = registry
                .members_of(&lazy, &mut |_, _| None)
                .expect("the type is known");
            assert!(!lazy.read().contains_key("__members__"));
            let expected = eager.read().get("__ref__").cloned().unwrap();
            assert_eq!(member_names(&built), member_names(&expected));
            assert!(!member_names(&built).is_empty());
            // The reference keeps what the first call built.
            let again = registry.members_of(&lazy, &mut |_, _| None).unwrap();
            let (V::Array(again), V::Array(first)) = (again, built) else {
                panic!("a member list is an array")
            };
            assert!(again.ptr_eq(&first));
        }
    }

    #[test]
    fn a_members_reference_the_typer_left_asks_it_on_the_first_get() {
        use crate::macro_system::value::MacroValue as V;
        let mut registry = ClassRegistry::new();
        let file = parser::parse_haxe_file(
            "alpha/Shape.hx",
            "package alpha; class Shape { public var width:Int; public function area():Int { return 0; } }",
            false,
        )
        .unwrap();
        registry.register_file(&file);
        let id = crate::tast::TypeId::from_raw(7);
        let entry = |name: &str| {
            V::object(ObjectFields::from([
                ("name".to_string(), V::from_str(name)),
                (
                    "type".to_string(),
                    V::Type(crate::tast::TypeId::from_raw(3)),
                ),
            ]))
        };
        let marker = |is_static: bool| {
            let pending = V::Enum(
                Arc::from("Members"),
                Arc::from("Typed"),
                Arc::new(vec![V::Type(id), V::Bool(is_static)]),
            );
            V::object(ObjectFields::from([("__members__".to_string(), pending)]))
        };
        let view = |fields: V, statics: V| {
            V::object(ObjectFields::from([
                ("name".to_string(), V::from_str("Shape")),
                ("pack".to_string(), V::array(vec![V::from_str("alpha")])),
                ("module".to_string(), V::from_str("alpha.Shape")),
                ("fields".to_string(), fields),
                ("statics".to_string(), statics),
            ]))
        };
        let typer_entries = |is_static: bool| {
            if is_static {
                Vec::new()
            } else {
                vec![entry("area"), entry("extra")]
            }
        };
        let V::Object(eager) = registry.enrich_typed_view(
            view(
                reference(V::array(typer_entries(false))),
                reference(V::array(typer_entries(true))),
            ),
            Some(id),
        ) else {
            panic!("an enriched view is an object")
        };
        let asked = std::cell::RefCell::new(Vec::new());
        let mut typer = |t, is_static| {
            asked.borrow_mut().push((t, is_static));
            Some(typer_entries(is_static))
        };
        let V::Object(lazy) =
            registry.enrich_class_view(view(marker(false), marker(true)), id, &mut typer)
        else {
            panic!("an enriched view is an object")
        };
        for (key, is_static) in [("fields", false), ("statics", true)] {
            let members = |view: &crate::macro_system::value::Shared<ObjectFields>| {
                let Some(V::Object(reference)) = view.read().get(key).cloned() else {
                    panic!("a class view has {key}")
                };
                reference
            };
            let (eager, lazy) = (members(&eager), members(&lazy));
            assert!(lazy.read().contains_key("__members__"));
            let built = registry
                .members_of(&lazy, &mut typer)
                .expect("the typer answers");
            let expected = eager.read().get("__ref__").cloned().unwrap();
            assert_eq!(member_names(&built), member_names(&expected));
            // The reference keeps what the first call built.
            registry.members_of(&lazy, &mut typer).unwrap();
            assert_eq!(asked.borrow().last(), Some(&(id, is_static)));
        }
        assert_eq!(*asked.borrow(), [(id, false), (id, true)]);

        // A view the registry does not know keeps the typer's marker.
        let V::Object(bare) = marker(false) else {
            panic!("a marker is an object")
        };
        assert!(typed_members_of(&bare, &mut |_, _| None).is_none());
        assert!(bare.read().contains_key("__members__"));
        let built = typed_members_of(&bare, &mut |_, _| Some(vec![entry("one")])).unwrap();
        assert_eq!(member_names(&built), ["one"]);
        assert!(!bare.read().contains_key("__members__"));
    }

    #[test]
    fn runtime_short_names_keep_module_aliases_and_ambiguity_after_registration() {
        let mut registry = ClassRegistry::new();
        let first =
            parser::parse_haxe_file("alpha/Defs.hx", "package alpha; interface Choice {}", false)
                .unwrap();
        registry.register_file(&first);
        assert_eq!(registry.runtime_class_name("Choice"), Some("alpha.Choice"));
        assert_eq!(registry.runtime_class_name("Later"), None);
        let second = parser::parse_haxe_file(
            "beta/Defs.hx",
            "package beta; interface Choice {} interface Later {}",
            false,
        )
        .unwrap();
        registry.register_file(&second);
        assert_eq!(registry.runtime_class_name("Choice"), None);
        assert_eq!(
            registry.runtime_class_name("alpha.Choice"),
            Some("alpha.Choice")
        );
        assert_eq!(
            registry.runtime_class_name("beta.Choice"),
            Some("beta.Choice")
        );
        assert_eq!(registry.runtime_class_name("Later"), Some("beta.Later"));
        assert_eq!(registry.runtime_class_name("missing.Choice"), None);
    }
}
