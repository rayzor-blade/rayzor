//! Taking source files in: parsing, pre-registration, and the stdlib.

use super::*;

/// A macro view and what it was parsed from.
pub(crate) struct MacroView {
    source: String,
    config: parser::preprocessor::PreprocessorConfig,
    view: Option<Arc<parser::HaxeFile>>,
}

impl CompilationUnit {
    /// Imports and macro source views use the same editor overlay as roots.
    pub(crate) fn read_source(&self, path: impl AsRef<Path>) -> Result<String, std::io::Error> {
        let path = path.as_ref();
        if self.config.typecheck_only {
            self.macro_dependencies.register_source(path);
        }
        if let Some(source) = self
            .config
            .source_overrides
            .get(&source_file_identity(&path.to_string_lossy()))
        {
            return Ok(source.clone());
        }
        std::fs::read_to_string(path)
    }

    /// Parse a file with the compilation unit's preprocessor defines.
    pub(crate) fn parse_file(
        &self,
        filename: &str,
        source: &str,
    ) -> Result<parser::HaxeFile, String> {
        crate::macro_system::context_api::register_file_contents(filename, source);
        if self.config.typecheck_only && !filename.starts_with('<') {
            self.macro_dependencies.register_source(filename);
        }
        let config = self.preprocessor_config_for(filename);
        let mut file = parser::haxe_parser::parse_haxe_file_with_config(
            filename, source, true, true, &config,
        )?;
        crate::tast::ast_lowering::module_statics::desugar(&mut file);
        crate::tast::ast_lowering::coroutines::desugar(&mut file);
        // Every canonical parse feeds the static-signature index so call
        // sites can type not-yet-lowered statics from their declarations.
        {
            let mut index = self.static_sig_index.borrow_mut();
            index.preprocessor = self.preprocessor_config_for("<signature>");
            index.stdlib_preprocessor = self.preprocessor_config();
            index.stdlib_paths = self.config.stdlib_paths.clone();
            index.index_file(&file);
        }
        Ok(file)
    }

    /// The file as macro code sees it: re-parsed with `macro` defined when
    /// one of its conditions names `macro`, so a `#if macro` member exists
    /// for the macros that use it. `None` when the view is the file itself.
    pub(crate) fn macro_context_view(
        &self,
        file: &parser::HaxeFile,
        source: Option<&str>,
    ) -> Option<Arc<parser::HaxeFile>> {
        let read;
        let source = match source {
            Some(s) => s,
            None => {
                read = self.read_source(Path::new(&file.filename)).ok()?;
                &read
            }
        };
        let names_macro = source.lines().any(|line| {
            let line = line.trim_start();
            (line.starts_with("#if") || line.starts_with("#elseif"))
                && line
                    .split(|c: char| !c.is_alphanumeric() && c != '_')
                    .any(|word| word == "macro")
        });
        if !names_macro {
            return None;
        }
        let mut config = self.preprocessor_config_for(&file.filename);
        config.defines.insert("macro".to_string());
        if let Some(held) = self.macro_views.borrow().get(&file.filename)
            && held.source == source
            && held.config.defines == config.defines
            && held.config.values == config.values
        {
            return held.view.clone();
        }
        let view = parser::haxe_parser::parse_haxe_file_with_config(
            &file.filename,
            source,
            true,
            true,
            &config,
        )
        .ok()
        .map(|mut parsed| {
            crate::tast::ast_lowering::module_statics::desugar(&mut parsed);
            crate::tast::ast_lowering::coroutines::desugar(&mut parsed);
            Arc::new(parsed)
        });
        let held = MacroView {
            source: source.to_string(),
            config,
            view: view.clone(),
        };
        self.macro_views
            .borrow_mut()
            .insert(file.filename.clone(), held);
        view
    }

    /// Load standard library files
    /// This should be called FIRST, before any user files are added
    pub fn load_stdlib(&mut self) -> Result<(), String> {
        if !self.config.load_stdlib {
            return Ok(());
        }
        if self.config.use_library_state && !self.config.typecheck_only && !self.editor_preview {
            self.library_state_pending = true;
            return Ok(());
        }
        self.load_stdlib_from_source()
    }

    /// Loads a library that `load_stdlib` left waiting: from the carried state
    /// when it describes this compile, else from source.
    pub(crate) fn settle_library(&mut self) -> Result<(), String> {
        if !std::mem::take(&mut self.library_state_pending) || self.load_library_state() {
            return Ok(());
        }
        self.load_stdlib_from_source()
    }

    fn load_stdlib_from_source(&mut self) -> Result<(), String> {
        // Configure stdlib loader
        let mut loader_config = StdLibConfig::default();
        loader_config.std_paths = self.config.stdlib_paths.clone();
        loader_config.default_imports = self.config.default_stdlib_imports.clone();

        let mut loader = StdLibLoader::new(loader_config);
        loader.set_preprocessor_config(self.preprocessor_config());

        // Configure namespace resolver with stdlib paths for on-demand loading
        self.namespace_resolver
            .set_stdlib_paths(self.config.stdlib_paths.clone());

        // Load pre-compiled symbols from BLADE manifest if caching is enabled
        // Skip if lazy_stdlib is enabled (for faster cold start)
        // The carried symbol manifest restores the library's symbols without
        // the declarations a compile lowers against, so a program compiled
        // from it diverges from one compiled from source. Only editor
        // type-checking, which lowers nothing, uses it; RAYZOR_STDLIB_MANIFEST
        // opts a compile in (unsafe: results can differ from a source build).
        let use_manifest =
            self.config.typecheck_only || std::env::var_os("RAYZOR_STDLIB_MANIFEST").is_some();
        let bsym_loaded = if self.config.enable_cache && !self.config.lazy_stdlib && use_manifest {
            if self.load_stdlib_symbols() {
                debug!("BLADE symbols loaded, stdlib configured for cached resolution");
                true
            } else {
                debug!("No BLADE symbols available, falling back to on-demand loading");
                false
            }
        } else if self.config.lazy_stdlib {
            debug!("Lazy stdlib enabled - skipping upfront symbol registration for faster startup");
            self.register_builtin_globals();
            false
        } else {
            false
        };
        self.stdlib_manifest_loaded = bsym_loaded;
        self.macro_stdlib_from_source = !bsym_loaded;

        // Load default stdlib imports (StdTypes, etc.). The BLADE manifest
        // restores their SYMBOLS, so re-running pre-registration on top would
        // duplicate them — but it carries no DECLARATIONS, and the
        // static-signature index reads declarations to type call sites. Parse
        // the same files for that index alone, so a call resolves its declared
        // parameter types identically on both paths.
        if bsym_loaded {
            for file in loader.load_default_imports() {
                let Some(source) = file.input.as_deref() else {
                    continue;
                };
                self.parse_file(&file.filename, source)
                    .map_err(|e| format!("Parse error in {}: {}", file.filename, e))?;
            }
        } else {
            let default_files = loader.load_default_imports();
            for file in default_files {
                if let Some(source) = file.input.as_deref() {
                    self.pre_register_and_enums_from_source(&file.filename, source)?;
                }
                self.stdlib_files.push(file);
            }
            debug!("Loaded {} default stdlib imports", self.stdlib_files.len());
        }

        Ok(())
    }

    /// Set source paths for user code (for on-demand import loading)
    /// These paths are checked first when resolving imports
    pub fn set_source_paths(&mut self, paths: Vec<PathBuf>) {
        self.namespace_resolver.set_source_paths(paths);
    }

    /// Pre-register type declarations from a file without full compilation
    /// This is the first pass that registers class/interface/enum names in the namespace
    /// so they can be referenced by other files during full compilation
    pub(crate) fn pre_register_file_types(
        &mut self,
        filename: &str,
        source: &str,
    ) -> Result<(), String> {
        let ast_file = self
            .parse_file(filename, source)
            .map_err(|e| format!("Parse error in {}: {}", filename, e))?;

        self.pre_register_ast_file_types(&ast_file)
    }

    pub(crate) fn pre_register_ast_file_types(
        &mut self,
        ast_file: &parser::HaxeFile,
    ) -> Result<(), String> {
        use crate::tast::ast_lowering::AstLowering;

        // Create a temporary AstLowering instance just for pre-registration
        let dummy_interner_rc = Rc::new(RefCell::new(StringInterner::new()));

        let mut lowering = AstLowering::new(
            &mut self.string_interner,
            dummy_interner_rc,
            &mut self.symbol_table,
            &self.type_table,
            &mut self.scope_tree,
            &mut self.namespace_resolver,
            &mut self.import_resolver,
        );

        // Pre-register only - call the pre_register_file method
        lowering
            .pre_register_file(ast_file)
            .map_err(|e| format!("Pre-registration error in {}: {:?}", ast_file.filename, e))?;

        Ok(())
    }

    pub(crate) fn predeclare_import_signatures(
        &mut self,
        file: &parser::HaxeFile,
    ) -> Result<(), String> {
        use crate::tast::ast_lowering::AstLowering;
        let mut lowering = AstLowering::new(
            &mut self.string_interner,
            Rc::new(RefCell::new(StringInterner::new())),
            &mut self.symbol_table,
            &self.type_table,
            &mut self.scope_tree,
            &mut self.namespace_resolver,
            &mut self.import_resolver,
        );
        lowering.set_skip_stdlib_loading(true);
        lowering.set_static_sig_index(Rc::clone(&self.static_sig_index));
        lowering
            .lower_file(file)
            .map(|_| ())
            .map_err(|e| format!("Import signature error in {}: {:?}", file.filename, e))
    }

    /// Register only enum declarations from source into the symbol table.
    ///
    /// Used when loading from BLADE cache — the cached MIR has the compiled code
    /// but the symbol table needs enum declarations registered so that user code
    /// can resolve imported enum types and their variants.
    pub(crate) fn register_enums_from_source(&mut self, filename: &str, source: &str) {
        use crate::tast::ast_lowering::AstLowering;

        let ast_file = match self.parse_file(filename, source) {
            Ok(f) => f,
            Err(_) => return,
        };
        let file_id = self.register_source_location(filename, source);
        let dummy_interner_rc = Rc::new(RefCell::new(StringInterner::new()));

        let mut lowering = AstLowering::new(
            &mut self.string_interner,
            dummy_interner_rc,
            &mut self.symbol_table,
            &self.type_table,
            &mut self.scope_tree,
            &mut self.namespace_resolver,
            &mut self.import_resolver,
        );
        lowering.initialize_span_converter_with_filename(file_id, source.into(), filename.into());

        // Set package context from the parsed file
        if let Some(ref pkg) = ast_file.package {
            lowering.set_package_from_parts(&pkg.path);
        }

        // Lower enum and abstract declarations from cached files.
        // Class registration must go through the normal TAST pipeline
        // to avoid overwriting user imports.
        for decl in &ast_file.declarations {
            match decl {
                parser::TypeDeclaration::Enum(enum_decl) => {
                    let _ = lowering.lower_enum_declaration_public(enum_decl);
                }
                parser::TypeDeclaration::Abstract(abstract_decl) => {
                    // Pre-register abstract declarations so import resolution
                    // creates Abstract symbols instead of Class placeholders
                    let _ = lowering.pre_register_declaration(decl);
                    let _ = lowering.pre_register_abstract_fields(abstract_decl);
                    lowering.pre_register_abstract_casts(abstract_decl);
                }
                _ => {}
            }
        }
    }

    /// Combined pre-register types + enum registration from a single parse.
    /// Eliminates the double-parse that occurred when pre_register_file_types
    /// and register_enums_from_source were called separately.
    pub(crate) fn pre_register_and_enums_from_source(
        &mut self,
        filename: &str,
        source: &str,
    ) -> Result<(), String> {
        use crate::tast::ast_lowering::AstLowering;

        let ast_file = self
            .parse_file(filename, source)
            .map_err(|e| format!("Parse error in {}: {}", filename, e))?;
        let file_id = self.register_source_location(filename, source);
        let dummy_interner_rc = Rc::new(RefCell::new(StringInterner::new()));

        let mut lowering = AstLowering::new(
            &mut self.string_interner,
            dummy_interner_rc,
            &mut self.symbol_table,
            &self.type_table,
            &mut self.scope_tree,
            &mut self.namespace_resolver,
            &mut self.import_resolver,
        );
        lowering.initialize_span_converter_with_filename(file_id, source.into(), filename.into());

        // Pre-register types (classes, interfaces, enums, abstracts)
        lowering
            .pre_register_file(&ast_file)
            .map_err(|e| format!("Pre-registration error in {}: {:?}", filename, e))?;

        // Also register enums and abstracts from the same parsed AST
        if let Some(ref pkg) = ast_file.package {
            lowering.set_package_from_parts(&pkg.path);
        }
        for decl in &ast_file.declarations {
            match decl {
                parser::TypeDeclaration::Enum(enum_decl) => {
                    let _ = lowering.lower_enum_declaration_public(enum_decl);
                }
                parser::TypeDeclaration::Abstract(abstract_decl) => {
                    let _ = lowering.pre_register_declaration(decl);
                    let _ = lowering.pre_register_abstract_fields(abstract_decl);
                    lowering.pre_register_abstract_casts(abstract_decl);
                }
                parser::TypeDeclaration::Typedef(typedef_decl) => {
                    let _ = lowering.lower_typedef_declaration(typedef_decl);
                }
                _ => {}
            }
        }

        Ok(())
    }

    fn register_source_location(&mut self, filename: &str, source: &str) -> u32 {
        let id = *self
            .file_id_by_filename
            .entry(filename.into())
            .or_insert_with(|| {
                let id = self.next_file_id;
                self.next_file_id += 1;
                id
            });
        self.file_source_by_filename
            .insert(filename.into(), source.into());
        id
    }

    /// Add a user source file to the compilation unit
    pub fn add_file(&mut self, source: &str, file_path: &str) -> Result<(), String> {
        let haxe_file = self
            .parse_file(file_path, source)
            .map_err(|e| format!("Parse error in {}: {}", file_path, e))?;

        self.user_files.push(haxe_file);
        Ok(())
    }

    /// Add a file from filesystem path
    /// This resolves the file's path and loads it, making it easier to work with
    /// real projects on disk
    pub fn add_file_from_path(&mut self, path: &PathBuf) -> Result<(), String> {
        let source = self
            .read_source(path)
            .map_err(|e| format!("Failed to read file {:?}: {}", path, e))?;

        let file_path_str = path
            .to_str()
            .ok_or_else(|| format!("Invalid UTF-8 in path: {:?}", path))?;

        self.add_file(&source, file_path_str)
    }

    /// Add all .hx files from a directory (recursively)
    /// This is useful for loading entire source trees
    ///
    /// # Arguments
    /// * `dir_path` - The directory to scan for .hx files
    /// * `recursive` - Whether to scan subdirectories
    pub fn add_directory(&mut self, dir_path: &PathBuf, recursive: bool) -> Result<usize, String> {
        use std::fs;

        let mut added_count = 0;

        let mut paths: Vec<PathBuf> = fs::read_dir(dir_path)
            .map_err(|e| format!("Failed to read directory {:?}: {}", dir_path, e))?
            .map(|entry| {
                entry
                    .map(|e| e.path())
                    .map_err(|e| format!("Failed to read directory entry: {}", e))
            })
            .collect::<Result<_, _>>()?;
        paths.sort();

        for path in paths {
            if path.is_file() {
                if let Some(ext) = path.extension() {
                    if ext == "hx" {
                        self.add_file_from_path(&path)?;
                        added_count += 1;
                    }
                }
            } else if path.is_dir() && recursive {
                added_count += self.add_directory(&path, recursive)?;
            }
        }

        Ok(added_count)
    }

    /// Add an additional source path for import resolution (e.g. from an rpkg package).
    pub fn add_source_path(&mut self, path: PathBuf) {
        self.namespace_resolver.add_source_path(path);
    }
}
