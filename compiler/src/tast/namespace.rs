//! Namespace and Package Management
//!
//! This module provides infrastructure for managing package hierarchies,
//! namespace resolution, and import tracking for proper type path resolution.

use super::{InternedString, ScopeId, StringInterner, SymbolId};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

/// Unique identifier for a package
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct PackageId(u32);

impl PackageId {
    /// Create a new package ID
    pub fn new(id: u32) -> Self {
        PackageId(id)
    }

    /// Get the raw ID value
    pub fn as_raw(&self) -> u32 {
        self.0
    }

    /// Root package ID (no package)
    pub fn root() -> Self {
        PackageId(0)
    }
}

/// Information about a package in the hierarchy
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PackageInfo {
    /// Full package path (e.g., ["com", "example", "game"])
    pub full_path: Vec<InternedString>,

    /// Parent package (None for root)
    pub parent: Option<PackageId>,

    /// Symbols defined directly in this package
    pub symbols: BTreeMap<InternedString, SymbolId>,

    /// Sub-packages
    pub sub_packages: BTreeMap<InternedString, PackageId>,

    /// Package visibility (for internal packages)
    pub is_internal: bool,
}

impl PackageInfo {
    /// Create a new package info
    pub fn new(full_path: Vec<InternedString>, parent: Option<PackageId>) -> Self {
        PackageInfo {
            full_path,
            parent,
            symbols: BTreeMap::new(),
            sub_packages: BTreeMap::new(),
            is_internal: false,
        }
    }

    /// Get the package name (last segment of path)
    pub fn name(&self) -> Option<InternedString> {
        self.full_path.last().copied()
    }

    /// Get the full qualified path as a string
    pub fn qualified_path(&self, interner: &StringInterner) -> String {
        self.full_path
            .iter()
            .map(|&s| interner.get(s).unwrap_or("<unknown>"))
            .collect::<Vec<_>>()
            .join(".")
    }
}

/// Qualified path representing a type reference
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct QualifiedPath {
    /// Package path segments (e.g., ["com", "example"])
    pub package: Vec<InternedString>,

    /// Type name
    pub name: InternedString,
}

impl QualifiedPath {
    /// Create a new qualified path
    pub fn new(package: Vec<InternedString>, name: InternedString) -> Self {
        QualifiedPath { package, name }
    }

    /// Create from a simple name (no package)
    pub fn simple(name: InternedString) -> Self {
        QualifiedPath {
            package: Vec::new(),
            name,
        }
    }

    /// Get the full qualified name
    pub fn to_string(&self, interner: &StringInterner) -> String {
        if self.package.is_empty() {
            interner.get(self.name).unwrap_or("<unknown>").to_string()
        } else {
            format!(
                "{}.{}",
                self.package
                    .iter()
                    .map(|&s| interner.get(s).unwrap_or("<unknown>"))
                    .collect::<Vec<_>>()
                    .join("."),
                interner.get(self.name).unwrap_or("<unknown>")
            )
        }
    }
}

/// Import entry representing a single import statement
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ImportEntry {
    /// Full package path being imported
    pub package_path: QualifiedPath,

    /// Alias for the import (if any)
    pub alias: Option<InternedString>,

    /// For wildcard imports, specific exclusions
    pub exclusions: Vec<InternedString>,

    /// Whether this is a wildcard import (*)
    pub is_wildcard: bool,

    /// Source location for error reporting
    pub location: super::SourceLocation,
}

/// Manages package hierarchy and namespace resolution
#[derive(serde::Serialize, serde::Deserialize)]
pub struct NamespaceResolver {
    /// All packages by ID
    packages: BTreeMap<PackageId, PackageInfo>,

    /// Package lookup by full path
    package_paths: BTreeMap<Vec<InternedString>, PackageId>,

    /// Current package context
    current_package: Option<PackageId>,

    /// Next package ID
    next_package_id: u32,

    /// Files that have been loaded (to avoid reloading)
    loaded_files: BTreeSet<PathBuf>,

    /// Source paths for user code (checked first)
    source_paths: Vec<PathBuf>,

    /// Standard library paths (checked after source paths)
    stdlib_paths: Vec<PathBuf>,

    /// Type names each module declares, by package path then module name
    module_types: BTreeMap<Vec<InternedString>, BTreeMap<InternedString, BTreeSet<InternedString>>>,

    /// The package a module's private types register under, by package path
    /// then module name
    #[serde(default)]
    module_private_packages:
        BTreeMap<Vec<InternedString>, BTreeMap<InternedString, Vec<InternedString>>>,

    /// What searches of the file system found, as of the effects macros had
    /// been allowed when they were made.
    #[serde(skip)]
    found: std::sync::Mutex<Probes>,
}

/// The answers the file system gave the resolver, good while macros have had
/// no effect and the class paths are the same.
#[derive(Default)]
struct Probes {
    generation: u64,
    searched: rustc_hash::FxHashMap<String, std::sync::Arc<Searched>>,
    /// Where each path that exists leads once links are followed.
    canonical: rustc_hash::FxHashMap<PathBuf, PathBuf>,
    /// The names in each directory looked into, none where it cannot be read.
    listings: rustc_hash::FxHashMap<PathBuf, Option<BTreeSet<std::ffi::OsString>>>,
}

/// Where a qualified path was found.
struct Searched {
    /// Every module file of that name, in class path order.
    modules: Vec<PathBuf>,
    /// The module declaring it as a sub-type, when no module has its name.
    declared: Option<PathBuf>,
}

impl Searched {
    fn first(&self) -> Option<PathBuf> {
        self.modules.first().or(self.declared.as_ref()).cloned()
    }
}

impl NamespaceResolver {
    /// Create a new namespace resolver
    pub fn new() -> Self {
        let mut resolver = NamespaceResolver {
            packages: BTreeMap::new(),
            package_paths: BTreeMap::new(),
            current_package: None,
            next_package_id: 1, // 0 is reserved for root
            loaded_files: BTreeSet::new(),
            source_paths: Vec::new(),
            stdlib_paths: Vec::new(),
            module_types: BTreeMap::new(),
            module_private_packages: BTreeMap::new(),
            found: Default::default(),
        };

        // Create root package
        let root = PackageInfo::new(Vec::new(), None);
        resolver.packages.insert(PackageId::root(), root);
        resolver.package_paths.insert(Vec::new(), PackageId::root());

        resolver
    }

    /// Set source paths for user code (checked first during import resolution)
    pub fn set_source_paths(&mut self, paths: Vec<PathBuf>) {
        self.source_paths = paths;
        self.forget_searches();
    }

    fn forget_searches(&mut self) {
        *self.found.get_mut().unwrap_or_else(|e| e.into_inner()) = Probes::default();
    }

    /// `base/rel` exists with every component of `rel` spelled as on disk. A
    /// case-insensitive filesystem would otherwise give `MOTION.hx` for
    /// `Motion.hx`, where Haxe resolves modules case-sensitively. A directory
    /// is read once, so a module that is not there costs no lookup.
    fn module_exists(&self, base: &std::path::Path, rel: &str) -> bool {
        let mut dir = base.to_path_buf();
        for part in rel.split('/').filter(|part| !part.is_empty()) {
            let listed = self.probed(|probes| {
                probes
                    .listings
                    .entry(dir.clone())
                    .or_insert_with(|| {
                        std::fs::read_dir(&dir).ok().map(|entries| {
                            entries.flatten().map(|entry| entry.file_name()).collect()
                        })
                    })
                    .as_ref()
                    .map(|names| names.contains(std::ffi::OsStr::new(part)))
            });
            // An unreadable directory keeps the plain existence answer.
            if listed == Some(false) {
                return false;
            }
            dir.push(part);
        }
        base.join(rel).exists()
    }

    /// Runs `read` on the answers the file system has given, which are
    /// dropped once macros have had an effect.
    fn probed<R>(&self, read: impl FnOnce(&mut Probes) -> R) -> R {
        let generation = crate::macro_system::budget::effects_allowed();
        let mut probes = self.found.lock().unwrap_or_else(|e| e.into_inner());
        if probes.generation != generation {
            *probes = Probes {
                generation,
                ..Probes::default()
            };
        }
        read(&mut probes)
    }

    /// Add an additional source path (e.g. from an rpkg package).
    pub fn get_source_paths(&self) -> &[PathBuf] {
        &self.source_paths
    }

    pub fn add_source_path(&mut self, path: PathBuf) {
        if !self.source_paths.contains(&path) {
            self.source_paths.push(path);
            self.forget_searches();
        }
    }

    /// Set standard library paths (checked after source paths)
    /// Applies `moved` to every path this resolver holds.
    pub(crate) fn relocate(&mut self, moved: &dyn Fn(&mut PathBuf)) {
        self.loaded_files = std::mem::take(&mut self.loaded_files)
            .into_iter()
            .map(|mut path| {
                moved(&mut path);
                path
            })
            .collect();
        self.source_paths.iter_mut().for_each(&moved);
        self.stdlib_paths.iter_mut().for_each(&moved);
        self.forget_searches();
    }

    pub fn set_stdlib_paths(&mut self, paths: Vec<PathBuf>) {
        self.stdlib_paths = paths;
        self.forget_searches();
    }

    /// Record the types declared by module `module` of `package`.
    pub fn record_module_types(
        &mut self,
        package: Vec<InternedString>,
        module: InternedString,
        names: impl IntoIterator<Item = InternedString>,
    ) {
        self.module_types
            .entry(package)
            .or_default()
            .entry(module)
            .or_default()
            .extend(names);
    }

    /// Record the package under which module `module` of `package` registers
    /// its private types.
    pub fn record_module_private_package(
        &mut self,
        package: Vec<InternedString>,
        module: InternedString,
        private: Vec<InternedString>,
    ) {
        self.module_private_packages
            .entry(package)
            .or_default()
            .insert(module, private);
    }

    /// Whether module `module` of `package` declares a type called `name`.
    pub fn module_declares(
        &self,
        package: &[InternedString],
        module: InternedString,
        name: InternedString,
    ) -> bool {
        self.module_types
            .get(package)
            .and_then(|modules| modules.get(&module))
            .is_some_and(|names| names.contains(&name))
    }

    /// Mark a file as loaded
    pub fn mark_file_loaded(&mut self, path: PathBuf) {
        self.loaded_files
            .insert(path.canonicalize().unwrap_or(path));
    }

    /// Check if a file has been loaded
    pub fn is_file_loaded(&self, path: &std::path::Path) -> bool {
        if let Some(identity) = self.probed(|probes| probes.canonical.get(path).cloned()) {
            return self.loaded_files.contains(&identity);
        }
        match path.canonicalize() {
            Ok(identity) => {
                let loaded = self.loaded_files.contains(&identity);
                self.probed(|probes| probes.canonical.insert(path.to_path_buf(), identity));
                loaded
            }
            Err(_) => self.loaded_files.contains(path),
        }
    }

    /// Get all loaded files
    pub fn loaded_files(&self) -> &BTreeSet<PathBuf> {
        &self.loaded_files
    }

    /// Resolve a qualified path to a filesystem path
    /// Example: "haxe.iterators.ArrayIterator" -> "haxe/iterators/ArrayIterator.hx"
    ///
    /// Lookup order:
    /// 1. Source paths (project workspace)
    /// 2. Standard library paths
    ///
    /// Returns the first existing file path found, or None if not found
    /// Check if a qualified path refers to a file that is already loaded
    pub fn is_qualified_path_loaded(&self, qualified_path: &str) -> bool {
        self.search(qualified_path)
            .modules
            .iter()
            .any(|module| self.is_file_loaded(module))
    }

    pub fn resolve_qualified_path_to_file(&self, qualified_path: &str) -> Option<PathBuf> {
        self.resolve_qualified_path_impl(qualified_path, true)
    }

    /// Resolve a qualified path ignoring the loaded-files check.
    /// Used by import loading which needs to compile files even if BLADE cache
    /// has pre-registered their symbols (BLADE doesn't preserve full TAST state).
    pub fn resolve_qualified_path_to_file_force(&self, qualified_path: &str) -> Option<PathBuf> {
        self.resolve_qualified_path_impl(qualified_path, false)
    }

    fn resolve_qualified_path_impl(
        &self,
        qualified_path: &str,
        check_loaded: bool,
    ) -> Option<PathBuf> {
        let found = self.find_module_file(qualified_path)?;
        if check_loaded && self.is_file_loaded(&found) {
            // Already loaded from cache - skip
            return None;
        }
        Some(found)
    }

    /// The file of a module as the macro context sees it: `Mod.macro.hx` where
    /// there is one, else the file `qualified_path` names.
    pub fn resolve_macro_module_file(&self, qualified_path: &str) -> Option<PathBuf> {
        let variant = qualified_path.replace('.', "/") + ".macro.hx";
        self.source_paths
            .iter()
            .chain(self.stdlib_paths.iter())
            .find(|base| self.module_exists(base, &variant))
            .map(|base| base.join(&variant))
            .or_else(|| self.resolve_qualified_path_to_file_force(qualified_path))
    }

    /// The file `qualified_path` names.
    fn find_module_file(&self, qualified_path: &str) -> Option<PathBuf> {
        self.search(qualified_path).first()
    }

    /// Looks for `qualified_path` in the class paths, once while the file
    /// system is unchanged by macros and the class paths are the same.
    fn search(&self, qualified_path: &str) -> std::sync::Arc<Searched> {
        if let Some(known) = self.probed(|probes| probes.searched.get(qualified_path).cloned()) {
            return known;
        }
        let searched = std::sync::Arc::new(self.search_module_files(qualified_path));
        self.probed(|probes| {
            probes
                .searched
                .insert(qualified_path.to_string(), std::sync::Arc::clone(&searched))
        });
        searched
    }

    fn search_module_files(&self, qualified_path: &str) -> Searched {
        // Convert qualified path to file path
        // "haxe.iterators.ArrayIterator" -> "haxe/iterators/ArrayIterator.hx"
        let file_path = qualified_path.replace('.', "/") + ".hx";

        // Source paths (user workspace) come first, then the standard library.
        let modules: Vec<PathBuf> = self
            .source_paths
            .iter()
            .chain(self.stdlib_paths.iter())
            .filter(|base| self.module_exists(base, &file_path))
            .map(|base| base.join(&file_path))
            .collect();
        if !modules.is_empty() {
            return Searched {
                modules,
                declared: None,
            };
        }
        Searched {
            modules,
            declared: self.search_declaring_module(qualified_path),
        }
    }

    fn search_declaring_module(&self, qualified_path: &str) -> Option<PathBuf> {
        // Sub-type resolution: Haxe modules can contain multiple types.
        // For "rayzor.gpu.GraphicsTypes.TextureUsage", try each possible split:
        //   rayzor/gpu/GraphicsTypes.hx containing "class TextureUsage"
        // Only try splits where the sub-type starts with uppercase (class name).
        if qualified_path.contains('.') {
            let segments: Vec<&str> = qualified_path.split('.').collect();
            // Try splitting at each dot from right to left
            for split_at in (1..segments.len()).rev() {
                let sub_type = segments[split_at];
                // Sub-type must start with uppercase (class/enum/typedef name)
                if !sub_type
                    .chars()
                    .next()
                    .map(|c| c.is_uppercase())
                    .unwrap_or(false)
                {
                    continue;
                }
                let module_path = segments[..split_at].join("/") + ".hx";

                let all_paths = self.source_paths.iter().chain(self.stdlib_paths.iter());
                for base in all_paths {
                    let full_path = base.join(&module_path);
                    if self.module_exists(base, &module_path) {
                        if let Ok(content) = std::fs::read_to_string(&full_path) {
                            let declares = Self::declaring_keyword(&content, sub_type).is_some();
                            if declares {
                                return Some(full_path);
                            }
                        }
                    }
                }
            }
        }

        None
    }

    /// Keyword declaring `name` in `content`: `interface IMap<K, V> {` declares
    /// IMap as much as `interface IMap {` does, so the name ends at any
    /// non-identifier character.
    fn declaring_keyword(content: &str, name: &str) -> Option<&'static str> {
        ["class", "interface", "enum", "typedef", "abstract"]
            .into_iter()
            .find(|kw| {
                let needle = format!("{kw} {name}");
                content.match_indices(&needle).any(|(i, m)| {
                    content[i + m.len()..]
                        .chars()
                        .next()
                        .map_or(true, |c| !(c.is_alphanumeric() || c == '_'))
                })
            })
    }

    /// The keyword declaring the type at `qualified_path`, read from its source,
    /// so an import can mint a placeholder of the right kind before the module
    /// is lowered.
    pub fn declared_kind(&self, qualified_path: &str) -> Option<&'static str> {
        let name = qualified_path.rsplit('.').next()?;
        let file = self.resolve_qualified_path_to_file_force(qualified_path)?;
        let content = std::fs::read_to_string(file).ok()?;
        Self::declaring_keyword(&content, name)
    }

    /// Non-private classes and abstracts declared at the top level of the
    /// module at `qualified_path`, in declaration order: what `using` of that
    /// module brings into scope.
    pub fn module_class_names(&self, qualified_path: &str) -> Vec<String> {
        self.search(qualified_path)
            .modules
            .first()
            .and_then(|file| std::fs::read_to_string(file).ok())
            .map(|content| Self::top_level_class_names(&content))
            .unwrap_or_default()
    }

    fn top_level_class_names(content: &str) -> Vec<String> {
        let bytes = content.as_bytes();
        let mut names = Vec::new();
        let (mut i, mut depth) = (0usize, 0usize);
        // `declaring`: the next word names a class; `skipping`: it names
        // some other type.
        let (mut declaring, mut skipping, mut private) = (false, false, false);
        while i < bytes.len() {
            match bytes[i] {
                b'/' if bytes.get(i + 1) == Some(&b'/') => {
                    while i < bytes.len() && bytes[i] != b'\n' {
                        i += 1;
                    }
                }
                b'/' if bytes.get(i + 1) == Some(&b'*') => {
                    i += 2;
                    while i < bytes.len() && !(bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/'))
                    {
                        i += 1;
                    }
                    i += 1;
                }
                quote @ (b'"' | b'\'') => {
                    i += 1;
                    while i < bytes.len() && bytes[i] != quote {
                        i += if bytes[i] == b'\\' { 2 } else { 1 };
                    }
                }
                b'{' => depth += 1,
                b'}' => depth = depth.saturating_sub(1),
                c if c.is_ascii_alphabetic() || c == b'_' => {
                    let start = i;
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                    {
                        i += 1;
                    }
                    if depth == 0 {
                        match &content[start..i] {
                            "class" | "abstract" => (declaring, skipping) = (true, false),
                            "private" => private = true,
                            "enum" | "interface" | "typedef" => skipping = !declaring,
                            word if declaring || skipping => {
                                if declaring && !private {
                                    names.push(word.to_string());
                                }
                                (declaring, skipping, private) = (false, false, false);
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
                _ => {}
            }
            i += 1;
        }
        names
    }

    /// Resolve a QualifiedPath to a filesystem path
    pub fn resolve_to_file(
        &self,
        path: &QualifiedPath,
        interner: &StringInterner,
    ) -> Option<PathBuf> {
        let qualified_str = path.to_string(interner);
        self.resolve_qualified_path_to_file(&qualified_str)
    }

    /// Get or create a package by path
    pub fn get_or_create_package(&mut self, path: Vec<InternedString>) -> PackageId {
        if let Some(&id) = self.package_paths.get(&path) {
            return id;
        }

        // Create parent packages if needed
        let parent_id = if path.is_empty() {
            None
        } else {
            let parent_path = path[..path.len() - 1].to_vec();
            Some(self.get_or_create_package(parent_path))
        };

        // Create new package
        let id = PackageId::new(self.next_package_id);
        self.next_package_id += 1;

        let mut package = PackageInfo::new(path.clone(), parent_id);

        // Register in parent
        if let Some(parent_id) = parent_id {
            if let Some(parent) = self.packages.get_mut(&parent_id) {
                if let Some(name) = path.last() {
                    parent.sub_packages.insert(*name, id);
                }
            }
        }

        self.packages.insert(id, package);
        self.package_paths.insert(path, id);

        id
    }

    /// Set the current package context
    pub fn set_current_package(&mut self, package_id: Option<PackageId>) {
        self.current_package = package_id;
    }

    /// Get the current package
    pub fn current_package(&self) -> Option<PackageId> {
        self.current_package
    }

    /// Register a symbol in a package
    pub fn register_symbol(
        &mut self,
        package_id: PackageId,
        name: InternedString,
        symbol_id: SymbolId,
    ) {
        if let Some(package) = self.packages.get_mut(&package_id) {
            package.symbols.insert(name, symbol_id);
        }
    }

    /// Look up a symbol by qualified path
    pub fn lookup_symbol(&self, path: &QualifiedPath) -> Option<SymbolId> {
        if let Some(&package_id) = self.package_paths.get(&path.package) {
            if let Some(package) = self.packages.get(&package_id) {
                if let Some(symbol) = package.symbols.get(&path.name) {
                    return Some(*symbol);
                }
            }
        }
        // Module subtypes share their module's package in the symbol table,
        // or sit in its private package when the module declares them private.
        let (module, package) = path.package.split_last()?;
        if !self.module_declares(package, *module, path.name) {
            return None;
        }
        let named_in = |segments: &[InternedString]| {
            self.package_paths
                .get(segments)
                .and_then(|id| self.packages.get(id))
                .and_then(|package| package.symbols.get(&path.name))
                .copied()
        };
        self.module_private_packages
            .get(package)
            .and_then(|modules| modules.get(module))
            .and_then(|private| named_in(private.as_slice()))
            .or_else(|| named_in(package))
    }

    /// Debug: list all packages
    pub fn debug_list_packages(&self) -> Vec<Vec<InternedString>> {
        self.package_paths.keys().cloned().collect()
    }

    /// Find all symbols matching a name in the package hierarchy
    pub fn find_symbols_by_name(
        &self,
        name: InternedString,
        from_package: PackageId,
    ) -> Vec<(PackageId, SymbolId)> {
        let mut results = Vec::new();

        // Check current package and parents
        let mut current = Some(from_package);
        while let Some(package_id) = current {
            if let Some(package) = self.packages.get(&package_id) {
                if let Some(&symbol_id) = package.symbols.get(&name) {
                    results.push((package_id, symbol_id));
                }
                current = package.parent;
            } else {
                break;
            }
        }

        results
    }

    /// Get package info by ID
    pub fn get_package(&self, id: PackageId) -> Option<&PackageInfo> {
        self.packages.get(&id)
    }

    /// Get all sub-packages of a package
    pub fn get_sub_packages(&self, package_id: PackageId) -> Vec<(InternedString, PackageId)> {
        if let Some(package) = self.packages.get(&package_id) {
            package.sub_packages.iter().map(|(&k, &v)| (k, v)).collect()
        } else {
            Vec::new()
        }
    }

    /// Find the package containing a symbol
    pub fn find_package_by_symbol(&self, symbol_id: SymbolId) -> Option<PackageId> {
        for (&package_id, package) in &self.packages {
            if package.symbols.values().any(|&s| s == symbol_id) {
                return Some(package_id);
            }
        }
        None
    }

    /// Mark a package as internal
    pub fn set_package_internal(&mut self, package_id: PackageId, is_internal: bool) {
        if let Some(package) = self.packages.get_mut(&package_id) {
            package.is_internal = is_internal;
        }
    }

    /// Check if a package path exists
    pub fn has_package(&self, path: &[InternedString]) -> bool {
        self.package_paths.contains_key(path)
    }

    /// Get package ID by path
    pub fn get_package_by_path(&self, path: &[InternedString]) -> Option<PackageId> {
        self.package_paths.get(path).copied()
    }
}

/// Import resolver for managing import visibility and precedence
#[derive(serde::Serialize, serde::Deserialize)]
pub struct ImportResolver {
    /// Imports organized by scope
    imports_by_scope: BTreeMap<ScopeId, Vec<ImportEntry>>,

    /// Type aliases by scope and name
    aliases: BTreeMap<(ScopeId, InternedString), QualifiedPath>,
}

impl ImportResolver {
    /// Create a new import resolver
    pub fn new() -> Self {
        ImportResolver {
            imports_by_scope: BTreeMap::new(),
            aliases: BTreeMap::new(),
        }
    }

    /// Add an import to a scope
    /// Drops the imports made in `scope`.
    pub(crate) fn forget_scope(&mut self, scope: ScopeId) {
        self.imports_by_scope.remove(&scope);
        self.aliases.retain(|(owner, _), _| *owner != scope);
    }

    pub fn add_import(&mut self, scope: ScopeId, import: ImportEntry) {
        // Register alias if present
        if let Some(alias) = import.alias {
            self.aliases
                .insert((scope, alias), import.package_path.clone());
        }

        self.imports_by_scope
            .entry(scope)
            .or_insert_with(Vec::new)
            .push(import);
    }

    /// `import pkg.Mod;` brings in every type module `Mod` declares, which
    /// registers as `pkg.Name`.
    fn module_subtype(
        import: &ImportEntry,
        name: InternedString,
        ns: &NamespaceResolver,
    ) -> Option<QualifiedPath> {
        let module = &import.package_path;
        (!import.is_wildcard
            && import.alias.is_none()
            && ns.module_declares(&module.package, module.name, name))
        .then(|| QualifiedPath::new(module.package.clone(), name))
    }

    /// Resolve a type name in the context of imports. `scopes` is the lookup
    /// scope followed by its enclosing scopes: a file's imports sit in its
    /// package scope, outside the class and method scopes that name types.
    pub fn resolve_type(
        &self,
        name: InternedString,
        scopes: &[ScopeId],
        ns: &NamespaceResolver,
    ) -> Vec<QualifiedPath> {
        let mut candidates: Vec<QualifiedPath> = Vec::new();
        let push = |path: QualifiedPath, candidates: &mut Vec<QualifiedPath>| {
            if !candidates.contains(&path) {
                candidates.push(path);
            }
        };

        // Aliases first
        for scope in scopes {
            if let Some(path) = self.aliases.get(&(*scope, name)) {
                push(path.clone(), &mut candidates);
            }
        }

        // Check current package (types in same package are automatically visible)
        if let Some(pkg_id) = ns.current_package() {
            if let Some(package) = ns.get_package(pkg_id) {
                let path = QualifiedPath::new(package.full_path.clone(), name);
                if ns.lookup_symbol(&path).is_some() {
                    push(path, &mut candidates);
                }
            }
        }

        // Explicit imports, innermost scope first
        for imports in scopes.iter().filter_map(|s| self.imports_by_scope.get(s)) {
            for import in imports {
                if !import.is_wildcard && import.package_path.name == name {
                    push(import.package_path.clone(), &mut candidates);
                } else if let Some(path) = Self::module_subtype(import, name, ns) {
                    push(path, &mut candidates);
                } else if import.is_wildcard && !import.exclusions.contains(&name) {
                    // `import a.b.*` is entered as package `a` and name `b`. It
                    // offers only a type that package holds, so a name it does not
                    // supply stays free for the builtins.
                    let mut package = import.package_path.package.clone();
                    package.push(import.package_path.name);
                    let path = QualifiedPath::new(package, name);
                    if ns.lookup_symbol(&path).is_some() {
                        push(path, &mut candidates);
                    }
                }
            }
        }

        candidates
    }

    /// Get all imports for a scope
    pub fn get_imports(&self, scope: ScopeId) -> &[ImportEntry] {
        self.imports_by_scope
            .get(&scope)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tast::StringInterner;

    #[test]
    fn module_files_match_case_exactly() {
        let dir = std::env::temp_dir().join(format!("rz-case-{}", std::process::id()));
        let resolver = NamespaceResolver::new();
        std::fs::create_dir_all(dir.join("pkg")).unwrap();
        std::fs::write(dir.join("Motion.hx"), "class Motion {}").unwrap();
        std::fs::write(dir.join("pkg/Css.hx"), "class Css {}").unwrap();
        assert!(resolver.module_exists(&dir, "Motion.hx"));
        assert!(resolver.module_exists(&dir, "pkg/Css.hx"));
        assert!(!resolver.module_exists(&dir, "MOTION.hx"));
        assert!(!resolver.module_exists(&dir, "PKG/Css.hx"));
        assert!(!resolver.module_exists(&dir, "pkg/CSS.hx"));
        std::fs::remove_file(dir.join("Motion.hx")).ok();
        std::fs::remove_file(dir.join("pkg/Css.hx")).ok();
    }

    #[test]
    fn test_package_hierarchy() {
        let mut interner = StringInterner::new();
        let mut resolver = NamespaceResolver::new();

        let com = interner.intern("com");
        let example = interner.intern("example");
        let game = interner.intern("game");

        let package_id = resolver.get_or_create_package(vec![com, example, game]);

        let package = resolver.get_package(package_id).unwrap();
        assert_eq!(package.full_path.len(), 3);
        assert_eq!(package.qualified_path(&interner), "com.example.game");
    }

    #[test]
    fn test_symbol_registration() {
        let mut interner = StringInterner::new();
        let mut resolver = NamespaceResolver::new();

        let com = interner.intern("com");
        let example = interner.intern("example");
        let player = interner.intern("Player");

        let package_id = resolver.get_or_create_package(vec![com, example]);
        let symbol_id = SymbolId::from_raw(42);

        resolver.register_symbol(package_id, player, symbol_id);

        let path = QualifiedPath::new(vec![com, example], player);
        let found = resolver.lookup_symbol(&path);
        assert_eq!(found, Some(symbol_id));
    }

    #[test]
    fn module_qualified_names_reach_the_private_types_of_the_module() {
        let mut interner = StringInterner::new();
        let mut resolver = NamespaceResolver::new();
        let widgets = interner.intern("widgets");
        let styles = interner.intern("Styles");
        let private = interner.intern("_Styles");
        let align = interner.intern("Align");
        let home = resolver.get_or_create_package(vec![widgets, private]);
        let symbol = SymbolId::from_raw(7);
        resolver.register_symbol(home, align, symbol);
        resolver.record_module_types(vec![widgets], styles, [align]);
        resolver.record_module_private_package(vec![widgets], styles, vec![widgets, private]);
        assert_eq!(
            resolver.lookup_symbol(&QualifiedPath::new(vec![widgets, styles], align)),
            Some(symbol)
        );
        assert_eq!(
            resolver.lookup_symbol(&QualifiedPath::new(vec![widgets, private], align)),
            Some(symbol)
        );
        assert_eq!(
            resolver.lookup_symbol(&QualifiedPath::new(vec![widgets], align)),
            None
        );
    }

    #[test]
    fn a_wildcard_import_offers_only_the_types_its_package_holds() {
        let mut interner = StringInterner::new();
        let mut resolver = NamespaceResolver::new();
        let haxe = interner.intern("haxe");
        let io = interner.intern("io");
        let bytes = interner.intern("Bytes");
        let array = interner.intern("Array");
        let home = resolver.get_or_create_package(vec![haxe, io]);
        resolver.register_symbol(home, bytes, SymbolId::from_raw(3));
        let mut imports = ImportResolver::new();
        let scope = ScopeId::first();
        imports.add_import(
            scope,
            ImportEntry {
                package_path: QualifiedPath::new(vec![haxe], io),
                alias: None,
                exclusions: Vec::new(),
                is_wildcard: true,
                location: crate::tast::SourceLocation::unknown(),
            },
        );
        assert_eq!(
            imports.resolve_type(bytes, &[scope], &resolver),
            vec![QualifiedPath::new(vec![haxe, io], bytes)]
        );
        assert!(imports.resolve_type(array, &[scope], &resolver).is_empty());
    }

    #[test]
    fn module_qualified_names_only_resolve_declared_subtypes() {
        let mut interner = StringInterner::new();
        let mut resolver = NamespaceResolver::new();
        let widgets = interner.intern("widgets");
        let styles = interner.intern("Styles");
        let unrelated = interner.intern("Unrelated");
        let align = interner.intern("Align");
        let package = resolver.get_or_create_package(vec![widgets]);
        let symbol = SymbolId::from_raw(42);
        resolver.register_symbol(package, align, symbol);
        resolver.record_module_types(vec![widgets], styles, [align]);
        assert_eq!(
            resolver.lookup_symbol(&QualifiedPath::new(vec![widgets, styles], align)),
            Some(symbol)
        );
        assert_eq!(
            resolver.lookup_symbol(&QualifiedPath::new(vec![widgets, unrelated], align)),
            None
        );
    }
}
