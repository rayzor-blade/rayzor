//! Runtime plugin implementation
//!
//! This registers all runtime functions as a plugin

/// Thread-safe function pointer wrapper
pub struct FunctionPtr(*const u8);

unsafe impl Send for FunctionPtr {}
unsafe impl Sync for FunctionPtr {}

impl FunctionPtr {
    pub const fn new(ptr: *const u8) -> Self {
        FunctionPtr(ptr)
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.0
    }
}

/// Runtime symbol for inventory-based registration
pub struct RuntimeSymbol {
    pub name: &'static str,
    pub ptr: FunctionPtr,
}

inventory::collect!(RuntimeSymbol);

/// Register a runtime symbol
macro_rules! register_symbol {
    ($name:expr, $func:path) => {
        inventory::submit! {
            RuntimeSymbol {
                name: $name,
                ptr: FunctionPtr::new($func as *const u8),
            }
        }
    };
}

// ============================================================================
// Vec Functions (Simple pointer-based API)
// ============================================================================
register_symbol!("haxe_vec_new_ptr", crate::vec_plugin::haxe_vec_new_ptr);
register_symbol!("haxe_vec_push_ptr", crate::vec_plugin::haxe_vec_push_ptr);
register_symbol!("haxe_vec_get_ptr", crate::vec_plugin::haxe_vec_get_ptr);
register_symbol!("haxe_vec_len_ptr", crate::vec_plugin::haxe_vec_len_ptr);
register_symbol!("haxe_vec_free_ptr", crate::vec_plugin::haxe_vec_free_ptr);

// ============================================================================
// String Functions (Comprehensive Haxe String API)
// ============================================================================

// Creation
register_symbol!("haxe_string_new", crate::haxe_string::haxe_string_new);
register_symbol!(
    "haxe_string_from_cstr",
    crate::haxe_string::haxe_string_from_cstr
);
register_symbol!(
    "haxe_string_from_bytes",
    crate::haxe_string::haxe_string_from_bytes
);

// Properties
register_symbol!("haxe_string_length", crate::haxe_string::haxe_string_length);
register_symbol!(
    "haxe_string_char_at",
    crate::haxe_string::haxe_string_char_at
);
register_symbol!(
    "haxe_string_char_code_at",
    crate::haxe_string::haxe_string_char_code_at
);

// Operations
// Use the pointer-returning version from string.rs to avoid struct return ABI issues
register_symbol!("haxe_string_concat", crate::string::haxe_string_concat_ptr);
register_symbol!(
    "haxe_string_substring",
    crate::haxe_string::haxe_string_substring
);
register_symbol!("haxe_string_substr", crate::haxe_string::haxe_string_substr);
register_symbol!(
    "haxe_string_to_upper_case",
    crate::haxe_string::haxe_string_to_upper_case
);
register_symbol!(
    "haxe_string_to_lower_case",
    crate::haxe_string::haxe_string_to_lower_case
);
register_symbol!(
    "haxe_string_index_of",
    crate::haxe_string::haxe_string_index_of
);
register_symbol!(
    "haxe_string_compare",
    crate::haxe_string::haxe_string_compare
);
register_symbol!("haxe_string_hash", crate::haxe_string::haxe_string_hash);
// Commented out old out-param version to avoid conflicts
// register_symbol!("haxe_string_split", crate::haxe_string::haxe_string_split);
register_symbol!(
    "haxe_string_split_array",
    crate::haxe_string::haxe_string_split_array
);
register_symbol!(
    "haxe_string_replace",
    crate::haxe_string::haxe_string_replace
);
register_symbol!(
    "haxe_string_url_encode",
    crate::haxe_string::haxe_string_url_encode
);
register_symbol!(
    "haxe_string_url_decode",
    crate::haxe_string::haxe_string_url_decode
);
register_symbol!(
    "haxe_string_starts_with",
    crate::string::haxe_string_starts_with
);
register_symbol!(
    "haxe_string_ends_with",
    crate::string::haxe_string_ends_with
);
register_symbol!("haxe_string_contains", crate::string::haxe_string_contains);

// Memory
register_symbol!("haxe_string_free", crate::haxe_string::haxe_string_free);

// I/O
register_symbol!("haxe_string_print", crate::haxe_string::haxe_string_print);
register_symbol!(
    "haxe_string_println",
    crate::haxe_string::haxe_string_println
);
register_symbol!(
    "haxe_string_to_cstr",
    crate::haxe_string::haxe_string_to_cstr
);

// ============================================================================
// Array Functions (Generic Dynamic Array)
// ============================================================================

// Creation
register_symbol!("haxe_array_new", crate::haxe_array::haxe_array_new);
register_symbol!(
    "haxe_array_from_elements",
    crate::haxe_array::haxe_array_from_elements
);

// Properties
register_symbol!("haxe_array_length", crate::haxe_array::haxe_array_length);

// Access
register_symbol!("haxe_array_get", crate::haxe_array::haxe_array_get);
register_symbol!("haxe_array_set", crate::haxe_array::haxe_array_set);
register_symbol!(
    "haxe_array_push_typed",
    crate::haxe_array::haxe_array_push_typed
);
register_symbol!(
    "haxe_array_push_typed_slow",
    crate::haxe_array::haxe_array_push_typed_slow
);
register_symbol!(
    "haxe_array_push_typed_f64",
    crate::haxe_array::haxe_array_push_typed_f64
);
register_symbol!(
    "haxe_array_init_element_tag",
    crate::haxe_array::haxe_array_init_element_tag
);
register_symbol!(
    "haxe_array_mark_slot_layout",
    crate::haxe_array::haxe_array_mark_slot_layout
);
register_symbol!(
    "haxe_array_get_typed",
    crate::haxe_array::haxe_array_get_typed
);
register_symbol!(
    "haxe_array_set_typed",
    crate::haxe_array::haxe_array_set_typed
);
register_symbol!(
    "haxe_array_take_typed",
    crate::haxe_array::haxe_array_take_typed
);
register_symbol!(
    "haxe_array_unshift_typed",
    crate::haxe_array::haxe_array_unshift_typed
);
register_symbol!(
    "haxe_array_insert_typed",
    crate::haxe_array::haxe_array_insert_typed
);

register_symbol!("haxe_array_set_i64", crate::haxe_array::haxe_array_set_i64);
register_symbol!("haxe_array_set_f64", crate::haxe_array::haxe_array_set_f64);
register_symbol!(
    "haxe_array_set_null",
    crate::haxe_array::haxe_array_set_null
);
register_symbol!(
    "haxe_array_set_null_int",
    crate::haxe_array::haxe_array_set_null_int
);
register_symbol!("haxe_array_get_ptr", crate::haxe_array::haxe_array_get_ptr);

// Modification
register_symbol!("haxe_array_push", crate::haxe_array::haxe_array_push);
register_symbol!("haxe_array_pop", crate::haxe_array::haxe_array_pop);
register_symbol!("haxe_array_pop_i64", crate::haxe_array::haxe_array_pop_i64);
register_symbol!("haxe_array_pop_ptr", crate::haxe_array::haxe_array_pop_ptr);
register_symbol!(
    "haxe_array_pop_null_int",
    crate::haxe_array::haxe_array_pop_null_int
);
register_symbol!("haxe_array_insert", crate::haxe_array::haxe_array_insert);
register_symbol!("haxe_array_remove", crate::haxe_array::haxe_array_remove);
register_symbol!(
    "haxe_array_remove_value",
    crate::haxe_array::haxe_array_remove_value
);
register_symbol!(
    "haxe_array_remove_at",
    crate::haxe_array::haxe_array_remove_at
);
register_symbol!("haxe_array_reverse", crate::haxe_array::haxe_array_reverse);

// Operations
register_symbol!("haxe_array_copy", crate::haxe_array::haxe_array_copy);
register_symbol!("haxe_array_slice", crate::haxe_array::haxe_array_slice);
register_symbol!("haxe_array_join", crate::haxe_array::haxe_array_join);
register_symbol!(
    "haxe_array_join_typed",
    crate::haxe_array::haxe_array_join_typed
);
register_symbol!(
    "haxe_array_join_enum",
    crate::haxe_array::haxe_array_join_enum
);
register_symbol!("haxe_array_concat", crate::haxe_array::haxe_array_concat);
register_symbol!("haxe_array_splice", crate::haxe_array::haxe_array_splice);

// Search & Query
register_symbol!(
    "haxe_array_get_erased",
    crate::haxe_array::haxe_array_get_erased
);
register_symbol!(
    "haxe_array_set_erased",
    crate::haxe_array::haxe_array_set_erased
);
register_symbol!(
    "haxe_array_string_index_of",
    crate::haxe_array::haxe_array_string_index_of
);
register_symbol!(
    "haxe_array_typed_index_of",
    crate::haxe_array::haxe_array_typed_index_of
);
register_symbol!(
    "haxe_array_index_of",
    crate::haxe_array::haxe_array_index_of
);
register_symbol!(
    "haxe_array_last_index_of",
    crate::haxe_array::haxe_array_last_index_of
);
register_symbol!(
    "haxe_array_contains",
    crate::haxe_array::haxe_array_contains
);

// Mutation
register_symbol!("haxe_array_shift", crate::haxe_array::haxe_array_shift);
register_symbol!(
    "haxe_array_shift_ptr",
    crate::haxe_array::haxe_array_shift_ptr
);
register_symbol!(
    "haxe_array_shift_null_int",
    crate::haxe_array::haxe_array_shift_null_int
);
register_symbol!("haxe_array_unshift", crate::haxe_array::haxe_array_unshift);
register_symbol!("haxe_array_resize", crate::haxe_array::haxe_array_resize);
register_symbol!(
    "haxe_array_resize_null_int",
    crate::haxe_array::haxe_array_resize_null_int
);

// String representation
register_symbol!(
    "haxe_array_to_string",
    crate::haxe_array::haxe_array_to_string
);
register_symbol!(
    "haxe_array_to_string_f64",
    crate::haxe_array::haxe_array_to_string_f64
);
register_symbol!(
    "haxe_array_to_string_i64",
    crate::haxe_array::haxe_array_to_string_i64
);
register_symbol!(
    "haxe_array_to_string_bool",
    crate::haxe_array::haxe_array_to_string_bool
);
register_symbol!(
    "haxe_array_to_string_string",
    crate::haxe_array::haxe_array_to_string_string
);

// Higher-order methods
register_symbol!("haxe_array_map", crate::haxe_array::haxe_array_map);
register_symbol!("haxe_array_filter", crate::haxe_array::haxe_array_filter);
register_symbol!("haxe_array_sort", crate::haxe_array::haxe_array_sort);

// Memory
register_symbol!("haxe_array_free", crate::haxe_array::haxe_array_free);

// Specialized integer operations
register_symbol!(
    "haxe_array_push_i32",
    crate::haxe_array::haxe_array_push_i32
);
register_symbol!("haxe_array_get_i32", crate::haxe_array::haxe_array_get_i32);
register_symbol!(
    "haxe_array_push_i64",
    crate::haxe_array::haxe_array_push_i64
);
register_symbol!("haxe_array_get_i64", crate::haxe_array::haxe_array_get_i64);
register_symbol!(
    "haxe_array_push_f64",
    crate::haxe_array::haxe_array_push_f64
);
register_symbol!("haxe_array_get_f64", crate::haxe_array::haxe_array_get_f64);
register_symbol!(
    "haxe_array_push_any_f64",
    crate::haxe_array::haxe_array_push_any_f64
);
register_symbol!(
    "haxe_array_mark_int_elems",
    crate::haxe_array::haxe_array_mark_int_elems
);

// ============================================================================
// Math Functions
// ============================================================================

// Constants
register_symbol!("haxe_math_pi", crate::haxe_math::haxe_math_pi);
register_symbol!("haxe_math_e", crate::haxe_math::haxe_math_e);

// Basic operations
register_symbol!("haxe_math_abs", crate::haxe_math::haxe_math_abs);
register_symbol!("haxe_math_min", crate::haxe_math::haxe_math_min);
register_symbol!("haxe_math_max", crate::haxe_math::haxe_math_max);
register_symbol!("haxe_math_floor", crate::haxe_math::haxe_math_floor);
register_symbol!("haxe_math_ceil", crate::haxe_math::haxe_math_ceil);
register_symbol!("haxe_math_round", crate::haxe_math::haxe_math_round);
register_symbol!("haxe_math_fround", crate::haxe_math::haxe_math_fround);
register_symbol!("haxe_math_ffloor", crate::haxe_math::haxe_math_ffloor);
register_symbol!("haxe_math_fceil", crate::haxe_math::haxe_math_fceil);

// Trigonometric
register_symbol!("haxe_math_sin", crate::haxe_math::haxe_math_sin);
register_symbol!("haxe_math_cos", crate::haxe_math::haxe_math_cos);
register_symbol!("haxe_math_tan", crate::haxe_math::haxe_math_tan);
register_symbol!("haxe_math_asin", crate::haxe_math::haxe_math_asin);
register_symbol!("haxe_math_acos", crate::haxe_math::haxe_math_acos);
register_symbol!("haxe_math_atan", crate::haxe_math::haxe_math_atan);
register_symbol!("haxe_math_atan2", crate::haxe_math::haxe_math_atan2);

// Exponential and logarithmic
register_symbol!("haxe_math_exp", crate::haxe_math::haxe_math_exp);
register_symbol!("haxe_math_log", crate::haxe_math::haxe_math_log);
register_symbol!("haxe_math_pow", crate::haxe_math::haxe_math_pow);
register_symbol!("haxe_math_sqrt", crate::haxe_math::haxe_math_sqrt);

// Special
register_symbol!("haxe_math_is_nan", crate::haxe_math::haxe_math_is_nan);
register_symbol!("haxe_math_is_finite", crate::haxe_math::haxe_math_is_finite);
register_symbol!("haxe_math_random", crate::haxe_math::haxe_math_random);

// ============================================================================
// Sys Functions (System and I/O)
// ============================================================================

// Console I/O
register_symbol!("haxe_sys_print_int", crate::haxe_sys::haxe_sys_print_int);
register_symbol!(
    "haxe_sys_print_float",
    crate::haxe_sys::haxe_sys_print_float
);
register_symbol!("haxe_sys_print_bool", crate::haxe_sys::haxe_sys_print_bool);
register_symbol!("haxe_sys_println", crate::haxe_sys::haxe_sys_println);

// Trace (Runtime logging)
register_symbol!("haxe_trace_int", crate::haxe_sys::haxe_trace_int);
register_symbol!("haxe_trace_float", crate::haxe_sys::haxe_trace_float);
register_symbol!("haxe_trace_bool", crate::haxe_sys::haxe_trace_bool);
register_symbol!("haxe_trace_string", crate::haxe_sys::haxe_trace_string);
register_symbol!(
    "haxe_trace_string_struct",
    crate::haxe_sys::haxe_trace_string_struct
);
register_symbol!("haxe_trace_any", crate::haxe_sys::haxe_trace_any);
register_symbol!("haxe_trace_typed", crate::haxe_sys::haxe_trace_typed);
register_symbol!("haxe_trace_array", crate::haxe_sys::haxe_trace_array);

// Enum RTTI
register_symbol!("haxe_register_enum", crate::type_system::haxe_register_enum);
register_symbol!(
    "haxe_register_enum_start",
    crate::type_system::haxe_register_enum_start
);
register_symbol!(
    "haxe_register_enum_variant",
    crate::type_system::haxe_register_enum_variant
);
register_symbol!(
    "haxe_register_enum_finish",
    crate::type_system::haxe_register_enum_finish
);
register_symbol!(
    "haxe_enum_variant_name",
    crate::type_system::haxe_enum_variant_name
);
register_symbol!(
    "haxe_enum_get_name_boxed",
    crate::type_system::haxe_enum_get_name_boxed
);
register_symbol!(
    "haxe_enum_get_index",
    crate::type_system::haxe_enum_get_index
);
register_symbol!("haxe_enum_get_name", crate::type_system::haxe_enum_get_name);
register_symbol!(
    "haxe_enum_get_parameters",
    crate::type_system::haxe_enum_get_parameters
);
register_symbol!("haxe_std_is", crate::type_system::haxe_std_is);
register_symbol!(
    "haxe_std_is_dynamic_type",
    crate::reflect::haxe_std_is_dynamic_type
);
register_symbol!("haxe_std_downcast", crate::type_system::haxe_std_downcast);
// Type API enum wrappers (accept boxed DynamicValue*)
register_symbol!(
    "haxe_type_enum_index",
    crate::type_system::haxe_type_enum_index
);
register_symbol!(
    "haxe_type_enum_constructor",
    crate::type_system::haxe_type_enum_constructor
);
register_symbol!(
    "haxe_type_enum_parameters",
    crate::type_system::haxe_type_enum_parameters
);
register_symbol!("haxe_type_get_enum", crate::type_system::haxe_type_get_enum);
register_symbol!("haxe_type_enum_eq", crate::type_system::haxe_type_enum_eq);
// Type RTTI query functions
register_symbol!(
    "haxe_type_get_class_name",
    crate::type_system::haxe_type_get_class_name
);
register_symbol!(
    "haxe_type_get_super_class",
    crate::type_system::haxe_type_get_super_class
);
register_symbol!(
    "haxe_type_get_instance_fields",
    crate::type_system::haxe_type_get_instance_fields
);
register_symbol!(
    "haxe_type_get_class_fields",
    crate::type_system::haxe_type_get_class_fields
);
register_symbol!(
    "haxe_type_resolve_class",
    crate::type_system::haxe_type_resolve_class
);
register_symbol!(
    "haxe_type_resolve_enum",
    crate::type_system::haxe_type_resolve_enum
);
register_symbol!(
    "haxe_type_create_empty_instance",
    crate::type_system::haxe_type_create_empty_instance
);
register_symbol!(
    "haxe_type_create_instance",
    crate::type_system::haxe_type_create_instance
);
register_symbol!(
    "haxe_type_register_constructor",
    crate::type_system::haxe_type_register_constructor
);
register_symbol!(
    "haxe_type_get_enum_constructs",
    crate::type_system::haxe_type_get_enum_constructs
);
register_symbol!(
    "haxe_type_get_enum_name",
    crate::type_system::haxe_type_get_enum_name
);
register_symbol!(
    "haxe_type_all_enums",
    crate::type_system::haxe_type_all_enums
);
register_symbol!(
    "haxe_type_create_enum",
    crate::type_system::haxe_type_create_enum
);
register_symbol!(
    "haxe_type_create_enum_index",
    crate::type_system::haxe_type_create_enum_index
);
register_symbol!("haxe_trace_enum", crate::type_system::haxe_trace_enum);
register_symbol!(
    "haxe_trace_enum_boxed",
    crate::type_system::haxe_trace_enum_boxed
);
register_symbol!(
    "haxe_trace_enum_boxed_typed",
    crate::type_system::haxe_trace_enum_boxed_typed
);

// Object header introspection
register_symbol!(
    "haxe_object_get_type_id",
    crate::type_system::haxe_object_get_type_id
);
register_symbol!(
    "haxe_type_get_class",
    crate::type_system::haxe_type_get_class
);
register_symbol!(
    "haxe_iface_identity",
    crate::type_system::haxe_iface_identity
);
register_symbol!(
    "haxe_enum_nullary_cell",
    crate::type_system::haxe_enum_nullary_cell
);
register_symbol!(
    "haxe_enum_tag_dynamic",
    crate::type_system::haxe_enum_tag_dynamic
);
register_symbol!("haxe_generic_null", crate::type_system::haxe_generic_null);
register_symbol!(
    "haxe_generic_from_nullable",
    crate::type_system::haxe_generic_from_nullable
);
register_symbol!(
    "haxe_enum_register_parameter",
    crate::type_system::haxe_enum_register_parameter
);
register_symbol!(
    "haxe_object_is_instance",
    crate::type_system::haxe_object_is_instance
);
register_symbol!(
    "haxe_safe_downcast_class",
    crate::type_system::haxe_safe_downcast_class
);
register_symbol!(
    "haxe_register_interface_impl",
    crate::type_system::haxe_register_interface_impl
);
register_symbol!(
    "haxe_register_owned_mask",
    crate::type_system::haxe_register_owned_mask
);
register_symbol!(
    "haxe_object_free_deep",
    crate::type_system::haxe_object_free_deep
);
register_symbol!("haxe_region_new", crate::tree_region::haxe_region_new);
register_symbol!("haxe_region_alloc", crate::tree_region::haxe_region_alloc);
register_symbol!("haxe_region_free", crate::tree_region::haxe_region_free);

// Std.string() - Type-specific conversions
register_symbol!(
    "haxe_string_from_int",
    crate::haxe_sys::haxe_string_from_int
);
register_symbol!(
    "haxe_string_from_float",
    crate::haxe_sys::haxe_string_from_float
);
register_symbol!(
    "haxe_string_from_bool",
    crate::haxe_sys::haxe_string_from_bool
);
register_symbol!(
    "haxe_value_to_string_by_tag",
    crate::haxe_sys::haxe_value_to_string_by_tag
);
register_symbol!(
    "haxe_string_from_string",
    crate::haxe_sys::haxe_string_from_string
);
register_symbol!(
    "haxe_string_from_null",
    crate::haxe_sys::haxe_string_from_null
);
register_symbol!("haxe_string_literal", crate::haxe_sys::haxe_string_literal);
register_symbol!("haxe_string_upper", crate::haxe_sys::haxe_string_upper);
register_symbol!("haxe_string_lower", crate::haxe_sys::haxe_string_lower);

// String class methods (working with *const HaxeString from haxe_sys)
// These use `_ptr` suffix to avoid conflicts with haxe_string.rs module
register_symbol!("haxe_string_len", crate::haxe_sys::haxe_string_len);
register_symbol!(
    "haxe_string_char_at_ptr",
    crate::haxe_sys::haxe_string_char_at_ptr
);
register_symbol!(
    "haxe_string_char_code_at_ptr",
    crate::haxe_sys::haxe_string_char_code_at_ptr
);
register_symbol!(
    "haxe_string_char_code_at_null_int",
    crate::haxe_sys::haxe_string_char_code_at_null_int
);
register_symbol!(
    "haxe_string_char_code_at_null_int_slow",
    crate::haxe_sys::haxe_string_char_code_at_null_int_slow
);
register_symbol!(
    "haxe_string_index_of_ptr",
    crate::haxe_sys::haxe_string_index_of_ptr
);
register_symbol!(
    "haxe_string_last_index_of_ptr",
    crate::haxe_sys::haxe_string_last_index_of_ptr
);
register_symbol!(
    "haxe_string_substr_ptr",
    crate::haxe_sys::haxe_string_substr_ptr
);
register_symbol!(
    "haxe_string_substring_ptr",
    crate::haxe_sys::haxe_string_substring_ptr
);
register_symbol!(
    "haxe_string_from_char_code",
    crate::haxe_sys::haxe_string_from_char_code
);
register_symbol!("haxe_string_copy", crate::haxe_sys::haxe_string_copy);
register_symbol!(
    "haxe_string_split_ptr",
    crate::haxe_sys::haxe_string_split_ptr
);

// Program control
register_symbol!("haxe_sys_exit", crate::haxe_sys::haxe_sys_exit);
register_symbol!("haxe_sys_time", crate::haxe_sys::haxe_sys_time);
register_symbol!(
    "haxe_sys_timestamp_ms",
    crate::haxe_sys::haxe_sys_timestamp_ms
);
register_symbol!("haxe_sys_args_count", crate::haxe_sys::haxe_sys_args_count);
register_symbol!("haxe_sys_args", crate::haxe_sys::haxe_sys_args);
register_symbol!(
    "rayzor_init_args_from_argv",
    crate::haxe_sys::rayzor_init_args_from_argv
);

// Environment
register_symbol!("haxe_sys_get_env", crate::haxe_sys::haxe_sys_get_env);
register_symbol!("haxe_sys_put_env", crate::haxe_sys::haxe_sys_put_env);
register_symbol!(
    "haxe_sys_environment",
    crate::haxe_sys::haxe_sys_environment
);

// Working directory
register_symbol!("haxe_sys_get_cwd", crate::haxe_sys::haxe_sys_get_cwd);
register_symbol!("haxe_sys_set_cwd", crate::haxe_sys::haxe_sys_set_cwd);

// Sleep
register_symbol!("haxe_sys_sleep", crate::haxe_sys::haxe_sys_sleep);

// System info
register_symbol!(
    "haxe_sys_system_name",
    crate::haxe_sys::haxe_sys_system_name
);
register_symbol!("haxe_sys_cpu_arch", crate::haxe_sys::haxe_sys_cpu_arch);
register_symbol!("haxe_sys_cpu_time", crate::haxe_sys::haxe_sys_cpu_time);
register_symbol!(
    "haxe_sys_program_path",
    crate::haxe_sys::haxe_sys_program_path
);

// Command execution
register_symbol!("haxe_sys_command", crate::haxe_sys::haxe_sys_command);
register_symbol!(
    "haxe_sys_command_args",
    crate::haxe_sys::haxe_sys_command_args
);
register_symbol!("haxe_sys_get_char", crate::haxe_sys::haxe_sys_get_char);

// ============================================================================
// File I/O (sys.io.File)
// ============================================================================
register_symbol!(
    "haxe_file_get_content",
    crate::haxe_sys::haxe_file_get_content
);
register_symbol!(
    "haxe_file_save_content",
    crate::haxe_sys::haxe_file_save_content
);
register_symbol!("haxe_file_copy", crate::haxe_sys::haxe_file_copy);
register_symbol!("haxe_file_read", crate::haxe_sys::haxe_file_read);
register_symbol!("haxe_file_write", crate::haxe_sys::haxe_file_write);
register_symbol!("haxe_file_append", crate::haxe_sys::haxe_file_append);
register_symbol!("haxe_file_update", crate::haxe_sys::haxe_file_update);
register_symbol!("haxe_file_get_bytes", crate::haxe_sys::haxe_file_get_bytes);
register_symbol!(
    "haxe_file_save_bytes",
    crate::haxe_sys::haxe_file_save_bytes
);

// ============================================================================
register_symbol!("haxe_process_new", crate::haxe_sys::haxe_process_new);
register_symbol!("haxe_process_stdin", crate::haxe_sys::haxe_process_stdin);
register_symbol!("haxe_process_stdout", crate::haxe_sys::haxe_process_stdout);
register_symbol!("haxe_process_stderr", crate::haxe_sys::haxe_process_stderr);
register_symbol!("haxe_process_pid", crate::haxe_sys::haxe_process_pid);
register_symbol!(
    "haxe_process_has_exited",
    crate::haxe_sys::haxe_process_has_exited
);
register_symbol!("haxe_process_wait", crate::haxe_sys::haxe_process_wait);
register_symbol!("haxe_process_kill", crate::haxe_sys::haxe_process_kill);
register_symbol!("haxe_process_close", crate::haxe_sys::haxe_process_close);

// FileInput (sys.io.FileInput)
// ============================================================================
register_symbol!(
    "haxe_fileinput_read_byte",
    crate::haxe_sys::haxe_fileinput_read_byte
);
register_symbol!(
    "haxe_fileinput_read_bytes",
    crate::haxe_sys::haxe_fileinput_read_bytes
);
register_symbol!(
    "haxe_fileinput_read_bytes_buf",
    crate::haxe_sys::haxe_fileinput_read_bytes_buf
);
register_symbol!("haxe_fileinput_seek", crate::haxe_sys::haxe_fileinput_seek);
register_symbol!("haxe_fileinput_tell", crate::haxe_sys::haxe_fileinput_tell);
register_symbol!("haxe_fileinput_eof", crate::haxe_sys::haxe_fileinput_eof);
register_symbol!(
    "haxe_fileinput_close",
    crate::haxe_sys::haxe_fileinput_close
);
register_symbol!(
    "haxe_fileinput_read_line",
    crate::haxe_sys::haxe_fileinput_read_line
);
register_symbol!(
    "haxe_fileinput_read_all",
    crate::haxe_sys::haxe_fileinput_read_all
);

// ============================================================================
// FileOutput (sys.io.FileOutput)
// ============================================================================
register_symbol!(
    "haxe_fileoutput_write_byte",
    crate::haxe_sys::haxe_fileoutput_write_byte
);
register_symbol!(
    "haxe_fileoutput_write_bytes",
    crate::haxe_sys::haxe_fileoutput_write_bytes
);
register_symbol!(
    "haxe_fileoutput_write_bytes_buf",
    crate::haxe_sys::haxe_fileoutput_write_bytes_buf
);
register_symbol!(
    "haxe_fileoutput_seek",
    crate::haxe_sys::haxe_fileoutput_seek
);
register_symbol!(
    "haxe_fileoutput_tell",
    crate::haxe_sys::haxe_fileoutput_tell
);
register_symbol!(
    "haxe_fileoutput_flush",
    crate::haxe_sys::haxe_fileoutput_flush
);
register_symbol!(
    "haxe_fileoutput_close",
    crate::haxe_sys::haxe_fileoutput_close
);

// Standard streams (Sys.stdin/stdout/stderr)
register_symbol!("haxe_sys_stdin", crate::haxe_sys::haxe_sys_stdin);
register_symbol!("haxe_sys_stdout", crate::haxe_sys::haxe_sys_stdout);
register_symbol!("haxe_sys_stderr", crate::haxe_sys::haxe_sys_stderr);

// ============================================================================
// FileSystem (sys.FileSystem)
// ============================================================================
register_symbol!(
    "haxe_filesystem_exists",
    crate::haxe_sys::haxe_filesystem_exists
);
register_symbol!(
    "haxe_filesystem_is_directory",
    crate::haxe_sys::haxe_filesystem_is_directory
);
register_symbol!(
    "haxe_filesystem_is_file",
    crate::haxe_sys::haxe_filesystem_is_file
);
register_symbol!(
    "haxe_filesystem_create_directory",
    crate::haxe_sys::haxe_filesystem_create_directory
);
register_symbol!(
    "haxe_filesystem_delete_file",
    crate::haxe_sys::haxe_filesystem_delete_file
);
register_symbol!(
    "haxe_filesystem_delete_directory",
    crate::haxe_sys::haxe_filesystem_delete_directory
);
register_symbol!(
    "haxe_filesystem_rename",
    crate::haxe_sys::haxe_filesystem_rename
);
register_symbol!(
    "haxe_filesystem_full_path",
    crate::haxe_sys::haxe_filesystem_full_path
);
register_symbol!(
    "haxe_filesystem_absolute_path",
    crate::haxe_sys::haxe_filesystem_absolute_path
);
register_symbol!(
    "haxe_filesystem_stat",
    crate::haxe_sys::haxe_filesystem_stat
);
register_symbol!(
    "haxe_filesystem_read_directory",
    crate::haxe_sys::haxe_filesystem_read_directory
);

// ============================================================================
// Date Class
// ============================================================================
register_symbol!("haxe_date_new", crate::haxe_sys::haxe_date_new);
register_symbol!("haxe_date_now", crate::haxe_sys::haxe_date_now);
register_symbol!("haxe_date_from_time", crate::haxe_sys::haxe_date_from_time);
register_symbol!(
    "haxe_date_from_string",
    crate::haxe_sys::haxe_date_from_string
);
register_symbol!("haxe_date_get_time", crate::haxe_sys::haxe_date_get_time);
register_symbol!("haxe_date_get_hours", crate::haxe_sys::haxe_date_get_hours);
register_symbol!(
    "haxe_date_get_minutes",
    crate::haxe_sys::haxe_date_get_minutes
);
register_symbol!(
    "haxe_date_get_seconds",
    crate::haxe_sys::haxe_date_get_seconds
);
register_symbol!(
    "haxe_date_get_full_year",
    crate::haxe_sys::haxe_date_get_full_year
);
register_symbol!("haxe_date_get_month", crate::haxe_sys::haxe_date_get_month);
register_symbol!("haxe_date_get_date", crate::haxe_sys::haxe_date_get_date);
register_symbol!("haxe_date_get_day", crate::haxe_sys::haxe_date_get_day);
register_symbol!(
    "haxe_date_get_utc_hours",
    crate::haxe_sys::haxe_date_get_utc_hours
);
register_symbol!(
    "haxe_date_get_utc_minutes",
    crate::haxe_sys::haxe_date_get_utc_minutes
);
register_symbol!(
    "haxe_date_get_utc_seconds",
    crate::haxe_sys::haxe_date_get_utc_seconds
);
register_symbol!(
    "haxe_date_get_utc_full_year",
    crate::haxe_sys::haxe_date_get_utc_full_year
);
register_symbol!(
    "haxe_date_get_utc_month",
    crate::haxe_sys::haxe_date_get_utc_month
);
register_symbol!(
    "haxe_date_get_utc_date",
    crate::haxe_sys::haxe_date_get_utc_date
);
register_symbol!(
    "haxe_date_get_utc_day",
    crate::haxe_sys::haxe_date_get_utc_day
);
register_symbol!(
    "haxe_date_get_timezone_offset",
    crate::haxe_sys::haxe_date_get_timezone_offset
);
register_symbol!("haxe_date_to_string", crate::haxe_sys::haxe_date_to_string);

// ============================================================================
// Bytes (rayzor.Bytes / haxe.io.Bytes)
// ============================================================================
register_symbol!("haxe_bytes_alloc", crate::haxe_sys::haxe_bytes_alloc);
register_symbol!(
    "haxe_bytes_of_string",
    crate::haxe_sys::haxe_bytes_of_string
);
register_symbol!("haxe_bytes_of_hex", crate::haxe_sys::haxe_bytes_of_hex);
register_symbol!("haxe_bytes_of_data", crate::haxe_sys::haxe_bytes_of_data);
register_symbol!("haxe_bytes_fast_get", crate::haxe_sys::haxe_bytes_fast_get);
register_symbol!("haxe_bytes_length", crate::haxe_sys::haxe_bytes_length);
register_symbol!(
    "haxe_bytes_data_address",
    crate::haxe_sys::haxe_bytes_data_address
);
register_symbol!("haxe_bytes_get", crate::haxe_sys::haxe_bytes_get);
register_symbol!("haxe_bytes_set", crate::haxe_sys::haxe_bytes_set);
register_symbol!("haxe_bytes_sub", crate::haxe_sys::haxe_bytes_sub);
register_symbol!(
    "haxe_bytes_sub_u64lh",
    crate::haxe_sys::haxe_bytes_sub_u64lh
);
register_symbol!(
    "haxe_bytes_sub_base_u64lh",
    crate::haxe_sys::haxe_bytes_sub_base_u64lh
);
register_symbol!("haxe_bytes_blit", crate::haxe_sys::haxe_bytes_blit);
register_symbol!(
    "haxe_bytes_blit_into",
    crate::haxe_sys::haxe_bytes_blit_into
);
register_symbol!("haxe_bytes_fill", crate::haxe_sys::haxe_bytes_fill);
register_symbol!("haxe_bytes_compare", crate::haxe_sys::haxe_bytes_compare);
register_symbol!(
    "haxe_bytes_to_string",
    crate::haxe_sys::haxe_bytes_to_string
);
register_symbol!("haxe_bytes_to_hex", crate::haxe_sys::haxe_bytes_to_hex);
register_symbol!(
    "haxe_bytes_get_string",
    crate::haxe_sys::haxe_bytes_get_string
);
register_symbol!(
    "haxe_bytes_get_int16",
    crate::haxe_sys::haxe_bytes_get_int16
);
register_symbol!(
    "haxe_bytes_get_uint16",
    crate::haxe_sys::haxe_bytes_get_uint16
);
register_symbol!(
    "haxe_bytes_get_int32",
    crate::haxe_sys::haxe_bytes_get_int32
);
register_symbol!(
    "haxe_bytes_get_int64",
    crate::haxe_sys::haxe_bytes_get_int64
);
register_symbol!(
    "haxe_bytes_get_float",
    crate::haxe_sys::haxe_bytes_get_float
);
register_symbol!(
    "haxe_bytes_get_double",
    crate::haxe_sys::haxe_bytes_get_double
);
register_symbol!(
    "haxe_bytes_set_int16",
    crate::haxe_sys::haxe_bytes_set_int16
);
register_symbol!(
    "haxe_bytes_set_int32",
    crate::haxe_sys::haxe_bytes_set_int32
);
register_symbol!(
    "haxe_bytes_set_int64",
    crate::haxe_sys::haxe_bytes_set_int64
);
register_symbol!(
    "haxe_bytes_set_float",
    crate::haxe_sys::haxe_bytes_set_float
);
register_symbol!(
    "haxe_bytes_set_double",
    crate::haxe_sys::haxe_bytes_set_double
);
register_symbol!("haxe_bytes_free", crate::haxe_sys::haxe_bytes_free);

// ============================================================================
// StringMap<T> (haxe.ds.StringMap)
// ============================================================================
register_symbol!("haxe_stringmap_new", crate::haxe_sys::haxe_stringmap_new);
register_symbol!("haxe_stringmap_free", crate::haxe_sys::haxe_stringmap_free);
register_symbol!("haxe_stringmap_set", crate::haxe_sys::haxe_stringmap_set);
register_symbol!(
    "haxe_stringmap_get_typed",
    crate::haxe_sys::haxe_stringmap_get_typed
);
register_symbol!(
    "haxe_stringmap_get_null_int",
    crate::haxe_sys::haxe_stringmap_get_null_int
);
register_symbol!(
    "haxe_stringmap_set_typed",
    crate::haxe_sys::haxe_stringmap_set_typed
);
register_symbol!(
    "haxe_intmap_get_typed",
    crate::haxe_sys::haxe_intmap_get_typed
);
register_symbol!(
    "haxe_intmap_get_null_int",
    crate::haxe_sys::haxe_intmap_get_null_int
);
register_symbol!(
    "haxe_intmap_set_typed",
    crate::haxe_sys::haxe_intmap_set_typed
);
register_symbol!(
    "haxe_objectmap_get_typed",
    crate::haxe_sys::haxe_objectmap_get_typed
);
register_symbol!(
    "haxe_objectmap_set_typed",
    crate::haxe_sys::haxe_objectmap_set_typed
);
register_symbol!("haxe_stringmap_get", crate::haxe_sys::haxe_stringmap_get);
register_symbol!(
    "haxe_stringmap_exists",
    crate::haxe_sys::haxe_stringmap_exists
);
register_symbol!(
    "haxe_stringmap_remove",
    crate::haxe_sys::haxe_stringmap_remove
);
register_symbol!(
    "haxe_stringmap_clear",
    crate::haxe_sys::haxe_stringmap_clear
);
register_symbol!("haxe_stringmap_copy", crate::haxe_sys::haxe_stringmap_copy);
register_symbol!(
    "haxe_stringmap_count",
    crate::haxe_sys::haxe_stringmap_count
);
register_symbol!("haxe_stringmap_keys", crate::haxe_sys::haxe_stringmap_keys);
register_symbol!(
    "haxe_stringmap_to_string",
    crate::haxe_sys::haxe_stringmap_to_string
);
register_symbol!(
    "haxe_stringmap_to_string_typed",
    crate::haxe_sys::haxe_stringmap_to_string_typed
);

// ============================================================================
// IntMap<T> (haxe.ds.IntMap)
// ============================================================================
register_symbol!("haxe_intmap_new", crate::haxe_sys::haxe_intmap_new);
register_symbol!("haxe_intmap_free", crate::haxe_sys::haxe_intmap_free);
register_symbol!("haxe_intmap_set", crate::haxe_sys::haxe_intmap_set);
register_symbol!("haxe_intmap_get", crate::haxe_sys::haxe_intmap_get);
register_symbol!("haxe_intmap_exists", crate::haxe_sys::haxe_intmap_exists);
register_symbol!("haxe_intmap_remove", crate::haxe_sys::haxe_intmap_remove);
register_symbol!("haxe_intmap_clear", crate::haxe_sys::haxe_intmap_clear);
register_symbol!("haxe_intmap_copy", crate::haxe_sys::haxe_intmap_copy);
register_symbol!("haxe_intmap_count", crate::haxe_sys::haxe_intmap_count);
register_symbol!("haxe_intmap_keys", crate::haxe_sys::haxe_intmap_keys);
register_symbol!(
    "haxe_intmap_to_string",
    crate::haxe_sys::haxe_intmap_to_string
);
register_symbol!(
    "haxe_intmap_to_string_typed",
    crate::haxe_sys::haxe_intmap_to_string_typed
);
register_symbol!(
    "haxe_stringmap_keys_to_array",
    crate::haxe_sys::haxe_stringmap_keys_to_array
);
register_symbol!(
    "haxe_intmap_keys_to_array",
    crate::haxe_sys::haxe_intmap_keys_to_array
);
register_symbol!(
    "haxe_stringmap_values_to_array",
    crate::haxe_sys::haxe_stringmap_values_to_array
);
register_symbol!(
    "haxe_intmap_values_to_array",
    crate::haxe_sys::haxe_intmap_values_to_array
);

// ============================================================================
// ObjectMap<K,V> (haxe.ds.ObjectMap) — pointer identity keys
// ============================================================================
register_symbol!("haxe_objectmap_new", crate::haxe_sys::haxe_objectmap_new);
register_symbol!("haxe_objectmap_free", crate::haxe_sys::haxe_objectmap_free);
register_symbol!("haxe_objectmap_set", crate::haxe_sys::haxe_objectmap_set);
register_symbol!("haxe_objectmap_get", crate::haxe_sys::haxe_objectmap_get);
register_symbol!(
    "haxe_objectmap_exists",
    crate::haxe_sys::haxe_objectmap_exists
);
register_symbol!(
    "haxe_objectmap_remove",
    crate::haxe_sys::haxe_objectmap_remove
);
register_symbol!(
    "haxe_objectmap_clear",
    crate::haxe_sys::haxe_objectmap_clear
);
register_symbol!(
    "haxe_objectmap_count",
    crate::haxe_sys::haxe_objectmap_count
);
register_symbol!(
    "haxe_objectmap_to_string",
    crate::haxe_sys::haxe_objectmap_to_string
);
register_symbol!(
    "haxe_objectmap_to_string_typed",
    crate::haxe_sys::haxe_objectmap_to_string_typed
);
register_symbol!(
    "haxe_objectmap_keys_to_array",
    crate::haxe_sys::haxe_objectmap_keys_to_array
);
register_symbol!(
    "haxe_objectmap_values_to_array",
    crate::haxe_sys::haxe_objectmap_values_to_array
);
register_symbol!("haxe_objectmap_copy", crate::haxe_sys::haxe_objectmap_copy);

// ============================================================================
// Type System (Dynamic values and Std.string)
// ============================================================================

// Boxing functions: Convert concrete values to Dynamic
register_symbol!("haxe_box_int", crate::type_system::haxe_box_int);
register_symbol!("haxe_box_float", crate::type_system::haxe_box_float);
register_symbol!("haxe_box_bool", crate::type_system::haxe_box_bool);
register_symbol!("haxe_box_string", crate::type_system::haxe_box_string);
register_symbol!("haxe_box_null", crate::type_system::haxe_box_null);

// Unboxing functions: Extract concrete values from Dynamic
register_symbol!("haxe_unbox_int", crate::type_system::haxe_unbox_int);
register_symbol!("haxe_unbox_float", crate::type_system::haxe_unbox_float);
register_symbol!("haxe_unbox_bool", crate::type_system::haxe_unbox_bool);
register_symbol!("haxe_unbox_string", crate::type_system::haxe_unbox_string);

// Pointer-based boxing/unboxing for MIR (simpler ABI)
register_symbol!("haxe_box_int_ptr", crate::type_system::haxe_box_int_ptr);
register_symbol!("haxe_box_int64_ptr", crate::type_system::haxe_box_int64_ptr);
register_symbol!("haxe_box_float_ptr", crate::type_system::haxe_box_float_ptr);
register_symbol!("haxe_box_bool_ptr", crate::type_system::haxe_box_bool_ptr);
register_symbol!(
    "haxe_box_generic_ptr",
    crate::type_system::haxe_box_generic_ptr
);
register_symbol!(
    "haxe_value_to_string_with_metadata",
    crate::haxe_sys::haxe_value_to_string_with_metadata
);
register_symbol!("haxe_box_typed_ptr", crate::type_system::haxe_box_typed_ptr);
register_symbol!(
    "haxe_box_string_ptr",
    crate::type_system::haxe_box_string_ptr
);
register_symbol!(
    "haxe_box_haxestring_ptr",
    crate::type_system::haxe_box_haxestring_ptr
);
register_symbol!(
    "haxe_box_function_ptr",
    crate::type_system::haxe_box_function_ptr
);
register_symbol!("haxe_unbox_int_ptr", crate::type_system::haxe_unbox_int_ptr);
register_symbol!(
    "haxe_coerce_dynamic_to_int",
    crate::type_system::haxe_coerce_dynamic_to_int
);
register_symbol!(
    "haxe_unbox_scalar_or_addr",
    crate::type_system::haxe_unbox_scalar_or_addr
);
register_symbol!(
    "haxe_unbox_erased_return",
    crate::type_system::haxe_unbox_erased_return
);
register_symbol!(
    "haxe_unbox_generic_return",
    crate::type_system::haxe_unbox_generic_return
);
register_symbol!(
    "haxe_unbox_dynamic_return",
    crate::type_system::haxe_unbox_dynamic_return
);
register_symbol!(
    "haxe_adapt_generic_value",
    crate::type_system::haxe_adapt_generic_value
);
register_symbol!(
    "haxe_coerce_dynamic_to_float",
    crate::type_system::haxe_coerce_dynamic_to_float
);
register_symbol!(
    "haxe_dynamic_ref_equals",
    crate::type_system::haxe_dynamic_ref_equals
);
register_symbol!(
    "haxe_array_to_string_enum",
    crate::type_system::haxe_array_to_string_enum
);
register_symbol!(
    "haxe_array_to_string_layout",
    crate::type_system::haxe_array_to_string_layout
);
register_symbol!(
    "haxe_dynamic_equals",
    crate::type_system::haxe_dynamic_equals
);
register_symbol!(
    "haxe_dynamic_equals_typed",
    crate::type_system::haxe_dynamic_equals_typed
);
register_symbol!(
    "haxe_unbox_float_ptr",
    crate::type_system::haxe_unbox_float_ptr
);
register_symbol!(
    "haxe_unbox_bool_ptr",
    crate::type_system::haxe_unbox_bool_ptr
);

// Reference type boxing/unboxing (Classes, Enums, Anonymous, Arrays, etc.)
register_symbol!(
    "haxe_box_reference_ptr",
    crate::type_system::haxe_box_reference_ptr
);
register_symbol!("haxe_box_array_ptr", crate::type_system::haxe_box_array_ptr);
register_symbol!(
    "haxe_box_class_instance",
    crate::type_system::haxe_box_class_instance
);
register_symbol!(
    "haxe_unbox_reference_ptr",
    crate::type_system::haxe_unbox_reference_ptr
);
register_symbol!(
    "haxe_open_reference_box",
    crate::type_system::haxe_open_reference_box
);
register_symbol!(
    "haxe_unbox_type_handle",
    crate::type_system::haxe_unbox_type_handle
);

// Std class functions
register_symbol!("haxe_std_string", crate::type_system::haxe_std_string);
register_symbol!(
    "haxe_std_string_ptr",
    crate::type_system::haxe_std_string_ptr
);
register_symbol!("haxe_std_int", crate::type_system::haxe_std_int);
register_symbol!("haxe_std_parse_int", crate::type_system::haxe_std_parse_int);
register_symbol!(
    "haxe_checked_cast_basic",
    crate::type_system::haxe_checked_cast_basic
);
register_symbol!(
    "haxe_std_parse_int_box",
    crate::type_system::haxe_std_parse_int_box
);
register_symbol!(
    "haxe_std_parse_int_null_int",
    crate::type_system::haxe_std_parse_int_null_int
);
register_symbol!(
    "haxe_null_int_to_dynamic",
    crate::type_system::haxe_null_int_to_dynamic
);
register_symbol!(
    "haxe_null_int_from_dynamic",
    crate::type_system::haxe_null_int_from_dynamic
);
register_symbol!(
    "haxe_null_int_from_slot",
    crate::type_system::haxe_null_int_from_slot
);
register_symbol!(
    "haxe_null_int_to_string",
    crate::haxe_sys::haxe_null_int_to_string
);
register_symbol!(
    "haxe_std_parse_float",
    crate::type_system::haxe_std_parse_float
);
register_symbol!("haxe_std_random", crate::type_system::haxe_std_random);

// Memory management for Dynamic values
register_symbol!("haxe_free_dynamic", crate::type_system::haxe_free_dynamic);

// ============================================================================
// Concurrency Functions (Thread, Arc, Mutex, Channel)
// ============================================================================

// Thread functions
register_symbol!(
    "rayzor_thread_spawn",
    crate::concurrency::rayzor_thread_spawn
);
register_symbol!("rayzor_thread_join", crate::concurrency::rayzor_thread_join);
register_symbol!(
    "rayzor_thread_is_finished",
    crate::concurrency::rayzor_thread_is_finished
);
register_symbol!(
    "rayzor_thread_yield_now",
    crate::concurrency::rayzor_thread_yield_now
);
register_symbol!("rayzor_cpu_relax", crate::concurrency::rayzor_cpu_relax);
register_symbol!(
    "rayzor_thread_register_parkable",
    crate::concurrency::rayzor_thread_register_parkable
);
register_symbol!("rayzor_thread_park", crate::concurrency::rayzor_thread_park);
register_symbol!(
    "rayzor_thread_unpark",
    crate::concurrency::rayzor_thread_unpark
);
register_symbol!(
    "rayzor_thread_sleep",
    crate::concurrency::rayzor_thread_sleep
);
register_symbol!(
    "rayzor_thread_current_id",
    crate::concurrency::rayzor_thread_current_id
);
// Thread tracking for JIT safety
register_symbol!(
    "rayzor_wait_all_threads",
    crate::concurrency::rayzor_wait_all_threads
);
register_symbol!(
    "rayzor_active_thread_count",
    crate::concurrency::rayzor_active_thread_count
);

// Future functions
register_symbol!("rayzor_future_create", crate::future::rayzor_future_create);
register_symbol!(
    "rayzor_plugin_future_pending",
    crate::future::rayzor_plugin_future_pending
);
register_symbol!(
    "rayzor_plugin_future_resolve",
    crate::future::rayzor_plugin_future_resolve
);
register_symbol!(
    "rayzor_plugin_future_reject",
    crate::future::rayzor_plugin_future_reject
);
register_symbol!(
    "rayzor_plugin_string_data",
    crate::plugin_carriers::rayzor_plugin_string_data
);
register_symbol!(
    "rayzor_plugin_string_len",
    crate::plugin_carriers::rayzor_plugin_string_len
);
register_symbol!(
    "rayzor_plugin_string_new",
    crate::plugin_carriers::rayzor_plugin_string_new
);
register_symbol!(
    "rayzor_plugin_bytes_data",
    crate::plugin_carriers::rayzor_plugin_bytes_data
);
register_symbol!(
    "rayzor_plugin_bytes_data_mut",
    crate::plugin_carriers::rayzor_plugin_bytes_data_mut
);
register_symbol!(
    "rayzor_plugin_bytes_len",
    crate::plugin_carriers::rayzor_plugin_bytes_len
);
register_symbol!(
    "rayzor_plugin_bytes_new",
    crate::plugin_carriers::rayzor_plugin_bytes_new
);
register_symbol!(
    "rayzor_plugin_bytes_retain",
    crate::plugin_carriers::rayzor_plugin_bytes_retain
);
register_symbol!(
    "rayzor_plugin_bytes_release",
    crate::plugin_carriers::rayzor_plugin_bytes_release
);
register_symbol!(
    "rayzor_plugin_raise",
    crate::plugin_carriers::rayzor_plugin_raise
);
register_symbol!("rayzor_future_await", crate::future::rayzor_future_await);
register_symbol!("rayzor_future_then", crate::future::rayzor_future_then);
register_symbol!("rayzor_future_poll", crate::future::rayzor_future_poll);
register_symbol!(
    "rayzor_future_is_ready",
    crate::future::rayzor_future_is_ready
);
register_symbol!("rayzor_future_all", crate::future::rayzor_future_all);
register_symbol!(
    "rayzor_future_await_timeout",
    crate::future::rayzor_future_await_timeout
);
register_symbol!("rayzor_future_race", crate::future::rayzor_future_race);
register_symbol!("rayzor_future_cancel", crate::future::rayzor_future_cancel);
register_symbol!(
    "rayzor_future_is_cancelled",
    crate::future::rayzor_future_is_cancelled
);

// Arc functions
register_symbol!("rayzor_arc_init", crate::concurrency::rayzor_arc_init);
register_symbol!("rayzor_arc_clone", crate::concurrency::rayzor_arc_clone);
register_symbol!("rayzor_arc_get", crate::concurrency::rayzor_arc_get);
register_symbol!(
    "rayzor_arc_strong_count",
    crate::concurrency::rayzor_arc_strong_count
);
register_symbol!(
    "rayzor_arc_try_unwrap",
    crate::concurrency::rayzor_arc_try_unwrap
);
register_symbol!("rayzor_arc_as_ptr", crate::concurrency::rayzor_arc_as_ptr);

// Socket/Host networking functions
register_symbol!("rayzor_socket_new", crate::socket::rayzor_socket_new);
register_symbol!(
    "rayzor_socket_connect",
    crate::socket::rayzor_socket_connect
);
register_symbol!("rayzor_socket_bind", crate::socket::rayzor_socket_bind);
register_symbol!("rayzor_socket_listen", crate::socket::rayzor_socket_listen);
register_symbol!("rayzor_socket_accept", crate::socket::rayzor_socket_accept);
register_symbol!("rayzor_socket_close", crate::socket::rayzor_socket_close);
register_symbol!("rayzor_socket_read", crate::socket::rayzor_socket_read);
register_symbol!("rayzor_socket_write", crate::socket::rayzor_socket_write);
register_symbol!(
    "rayzor_socket_shutdown",
    crate::socket::rayzor_socket_shutdown
);
register_symbol!(
    "rayzor_socket_set_blocking",
    crate::socket::rayzor_socket_set_blocking
);
register_symbol!(
    "rayzor_socket_set_timeout",
    crate::socket::rayzor_socket_set_timeout
);
register_symbol!(
    "rayzor_socket_set_fast_send",
    crate::socket::rayzor_socket_set_fast_send
);
register_symbol!(
    "rayzor_socket_wait_for_read",
    crate::socket::rayzor_socket_wait_for_read
);
register_symbol!("rayzor_socket_peer", crate::socket::rayzor_socket_peer);
register_symbol!(
    "rayzor_socket_host_info",
    crate::socket::rayzor_socket_host_info
);
register_symbol!("rayzor_socket_select", crate::socket::rayzor_socket_select);
// SocketInput / SocketOutput byte-level I/O
register_symbol!(
    "rayzor_socket_get_input",
    crate::socket::rayzor_socket_get_input
);
register_symbol!(
    "rayzor_socket_get_output",
    crate::socket::rayzor_socket_get_output
);
register_symbol!(
    "rayzor_socket_read_byte",
    crate::socket::rayzor_socket_read_byte
);
register_symbol!(
    "rayzor_socket_read_bytes",
    crate::socket::rayzor_socket_read_bytes
);
register_symbol!(
    "rayzor_socket_write_byte",
    crate::socket::rayzor_socket_write_byte
);
register_symbol!(
    "rayzor_socket_write_bytes",
    crate::socket::rayzor_socket_write_bytes
);
register_symbol!(
    "rayzor_socket_write_string",
    crate::socket::rayzor_socket_write_string
);
register_symbol!("rayzor_socket_flush", crate::socket::rayzor_socket_flush);
register_symbol!("rayzor_host_new", crate::socket::rayzor_host_new);
register_symbol!("rayzor_host_get_ip", crate::socket::rayzor_host_get_ip);
register_symbol!(
    "rayzor_host_to_string",
    crate::socket::rayzor_host_to_string
);
register_symbol!("rayzor_host_reverse", crate::socket::rayzor_host_reverse);
register_symbol!(
    "rayzor_host_localhost",
    crate::socket::rayzor_host_localhost
);

// Box<T> functions
register_symbol!("rayzor_box_init", crate::box_runtime::rayzor_box_init);
register_symbol!("rayzor_box_unbox", crate::box_runtime::rayzor_box_unbox);
register_symbol!("rayzor_box_raw", crate::box_runtime::rayzor_box_raw);
register_symbol!("rayzor_box_free", crate::box_runtime::rayzor_box_free);

// TinyCC runtime compiler functions
#[cfg(feature = "tcc-runtime")]
register_symbol!(
    "rayzor_tcc_create",
    crate::tinycc_runtime::rayzor_tcc_create
);
#[cfg(feature = "tcc-runtime")]
register_symbol!(
    "rayzor_tcc_compile",
    crate::tinycc_runtime::rayzor_tcc_compile
);
#[cfg(feature = "tcc-runtime")]
register_symbol!(
    "rayzor_tcc_add_symbol",
    crate::tinycc_runtime::rayzor_tcc_add_symbol
);
#[cfg(feature = "tcc-runtime")]
register_symbol!(
    "rayzor_tcc_add_value_symbol",
    crate::tinycc_runtime::rayzor_tcc_add_value_symbol
);
#[cfg(feature = "tcc-runtime")]
register_symbol!(
    "rayzor_tcc_free_value",
    crate::tinycc_runtime::rayzor_tcc_free_value
);
#[cfg(feature = "tcc-runtime")]
register_symbol!(
    "rayzor_tcc_relocate",
    crate::tinycc_runtime::rayzor_tcc_relocate
);
#[cfg(feature = "tcc-runtime")]
register_symbol!(
    "rayzor_tcc_get_symbol",
    crate::tinycc_runtime::rayzor_tcc_get_symbol
);
#[cfg(feature = "tcc-runtime")]
register_symbol!(
    "rayzor_tcc_delete",
    crate::tinycc_runtime::rayzor_tcc_delete
);
#[cfg(feature = "tcc-runtime")]
register_symbol!(
    "rayzor_tcc_add_framework",
    crate::tinycc_runtime::rayzor_tcc_add_framework
);
#[cfg(feature = "tcc-runtime")]
register_symbol!(
    "rayzor_tcc_add_include_path",
    crate::tinycc_runtime::rayzor_tcc_add_include_path
);
#[cfg(feature = "tcc-runtime")]
register_symbol!(
    "rayzor_tcc_add_file",
    crate::tinycc_runtime::rayzor_tcc_add_file
);
#[cfg(feature = "tcc-runtime")]
register_symbol!(
    "rayzor_tcc_add_clib",
    crate::tinycc_runtime::rayzor_tcc_add_clib
);
#[cfg(feature = "tcc-runtime")]
register_symbol!("rayzor_tcc_call0", crate::tinycc_runtime::rayzor_tcc_call0);
#[cfg(feature = "tcc-runtime")]
register_symbol!("rayzor_tcc_call1", crate::tinycc_runtime::rayzor_tcc_call1);
#[cfg(feature = "tcc-runtime")]
register_symbol!("rayzor_tcc_call2", crate::tinycc_runtime::rayzor_tcc_call2);
#[cfg(feature = "tcc-runtime")]
register_symbol!("rayzor_tcc_call3", crate::tinycc_runtime::rayzor_tcc_call3);

// Mutex functions
register_symbol!("rayzor_mutex_init", crate::concurrency::rayzor_mutex_init);
register_symbol!("rayzor_mutex_lock", crate::concurrency::rayzor_mutex_lock);
register_symbol!(
    "rayzor_mutex_try_lock",
    crate::concurrency::rayzor_mutex_try_lock
);
register_symbol!(
    "rayzor_mutex_is_locked",
    crate::concurrency::rayzor_mutex_is_locked
);
register_symbol!(
    "rayzor_mutex_guard_get",
    crate::concurrency::rayzor_mutex_guard_get
);
register_symbol!(
    "rayzor_mutex_unlock",
    crate::concurrency::rayzor_mutex_unlock
);

// Channel functions
register_symbol!(
    "rayzor_channel_init",
    crate::concurrency::rayzor_channel_init
);
register_symbol!(
    "rayzor_channel_send",
    crate::concurrency::rayzor_channel_send
);
register_symbol!(
    "rayzor_channel_try_send",
    crate::concurrency::rayzor_channel_try_send
);
register_symbol!(
    "rayzor_channel_receive",
    crate::concurrency::rayzor_channel_receive
);
register_symbol!(
    "rayzor_channel_try_receive",
    crate::concurrency::rayzor_channel_try_receive
);
register_symbol!(
    "rayzor_channel_close",
    crate::concurrency::rayzor_channel_close
);
register_symbol!(
    "rayzor_channel_is_closed",
    crate::concurrency::rayzor_channel_is_closed
);
register_symbol!("rayzor_channel_len", crate::concurrency::rayzor_channel_len);
register_symbol!(
    "rayzor_channel_capacity",
    crate::concurrency::rayzor_channel_capacity
);
register_symbol!(
    "rayzor_channel_is_empty",
    crate::concurrency::rayzor_channel_is_empty
);
register_symbol!(
    "rayzor_channel_is_full",
    crate::concurrency::rayzor_channel_is_full
);

// Semaphore functions (for sys.thread.Lock and sys.thread.Semaphore)
register_symbol!(
    "rayzor_semaphore_init",
    crate::concurrency::rayzor_semaphore_init
);
register_symbol!(
    "rayzor_semaphore_acquire",
    crate::concurrency::rayzor_semaphore_acquire
);
register_symbol!(
    "rayzor_semaphore_try_acquire",
    crate::concurrency::rayzor_semaphore_try_acquire
);
register_symbol!(
    "rayzor_semaphore_release",
    crate::concurrency::rayzor_semaphore_release
);
register_symbol!(
    "rayzor_semaphore_count",
    crate::concurrency::rayzor_semaphore_count
);

// sys.thread.Lock wrapper functions
register_symbol!("sys_lock_wait", crate::concurrency::sys_lock_wait);

// sys.thread.Semaphore wrapper functions
register_symbol!(
    "sys_semaphore_try_acquire_nowait",
    crate::concurrency::sys_semaphore_try_acquire_nowait
);

// sys.thread.ThreadImpl
register_symbol!("rayzor_gc_finalise", crate::gc::rayzor_gc_finalise);
register_symbol!("rayzor_gc_collect", crate::gc::rayzor_gc_collect);
register_symbol!("rayzor_fiber_new", crate::fiber::rayzor_fiber_new);
register_symbol!("rayzor_fiber_resume", crate::fiber::rayzor_fiber_resume);
register_symbol!("rayzor_fiber_yield", crate::fiber::rayzor_fiber_yield);
register_symbol!("rayzor_fiber_free", crate::fiber::rayzor_fiber_free);
register_symbol!("rayzor_fiber_set_data", crate::fiber::rayzor_fiber_set_data);
register_symbol!(
    "rayzor_fiber_current_data",
    crate::fiber::rayzor_fiber_current_data
);
register_symbol!(
    "sys_thread_impl_create",
    crate::concurrency::sys_thread_impl_create
);
register_symbol!(
    "sys_thread_impl_current",
    crate::concurrency::sys_thread_impl_current
);
register_symbol!(
    "sys_thread_impl_get_name",
    crate::concurrency::sys_thread_impl_get_name
);
register_symbol!(
    "sys_thread_impl_set_name",
    crate::concurrency::sys_thread_impl_set_name
);

// rayzor.concurrent.Select — Multi-channel non-deterministic receive
register_symbol!("rayzor_select_recv", crate::concurrency::rayzor_select_recv);
register_symbol!(
    "rayzor_select_try_recv",
    crate::concurrency::rayzor_select_try_recv
);
register_symbol!(
    "rayzor_select_result_free",
    crate::concurrency::rayzor_select_result_free
);
register_symbol!(
    "rayzor_select_result_index",
    crate::concurrency::rayzor_select_result_index
);
register_symbol!(
    "rayzor_select_result_value",
    crate::concurrency::rayzor_select_result_value
);

// sys.thread.Tls<T> — Thread-Local Storage
register_symbol!("sys_tls_new", crate::concurrency::sys_tls_new);
register_symbol!("sys_tls_get_value", crate::concurrency::sys_tls_get_value);
register_symbol!("sys_tls_set_value", crate::concurrency::sys_tls_set_value);

// sys.thread.Mutex wrapper functions
register_symbol!("sys_mutex_alloc", crate::concurrency::sys_mutex_alloc);
register_symbol!("sys_mutex_acquire", crate::concurrency::sys_mutex_acquire);
register_symbol!(
    "sys_mutex_try_acquire",
    crate::concurrency::sys_mutex_try_acquire
);
register_symbol!("sys_mutex_release", crate::concurrency::sys_mutex_release);

// sys.thread.Deque<T>
register_symbol!("sys_deque_alloc", crate::concurrency::sys_deque_alloc);
register_symbol!("sys_deque_add", crate::concurrency::sys_deque_add);
register_symbol!("sys_deque_push", crate::concurrency::sys_deque_push);
register_symbol!("sys_deque_pop", crate::concurrency::sys_deque_pop);

// sys.thread.Condition
register_symbol!(
    "sys_condition_alloc",
    crate::concurrency::sys_condition_alloc
);
register_symbol!(
    "sys_condition_acquire",
    crate::concurrency::sys_condition_acquire
);
register_symbol!(
    "sys_condition_try_acquire",
    crate::concurrency::sys_condition_try_acquire
);
register_symbol!(
    "sys_condition_release",
    crate::concurrency::sys_condition_release
);
register_symbol!("sys_condition_wait", crate::concurrency::sys_condition_wait);
register_symbol!(
    "sys_condition_signal",
    crate::concurrency::sys_condition_signal
);
register_symbol!(
    "sys_condition_broadcast",
    crate::concurrency::sys_condition_broadcast
);

// ============================================================================
// Generic Vec<T> Functions
// ============================================================================

// Vec<Int> -> VecI32
register_symbol!("rayzor_vec_i32_new", crate::generic_vec::rayzor_vec_i32_new);
register_symbol!(
    "rayzor_vec_i32_with_capacity",
    crate::generic_vec::rayzor_vec_i32_with_capacity
);
register_symbol!(
    "rayzor_vec_i32_push",
    crate::generic_vec::rayzor_vec_i32_push
);
register_symbol!("rayzor_vec_i32_pop", crate::generic_vec::rayzor_vec_i32_pop);
register_symbol!("rayzor_vec_i32_get", crate::generic_vec::rayzor_vec_i32_get);
register_symbol!("rayzor_vec_i32_set", crate::generic_vec::rayzor_vec_i32_set);
register_symbol!("rayzor_vec_i32_len", crate::generic_vec::rayzor_vec_i32_len);
register_symbol!(
    "rayzor_vec_i32_capacity",
    crate::generic_vec::rayzor_vec_i32_capacity
);
register_symbol!(
    "rayzor_vec_i32_is_empty",
    crate::generic_vec::rayzor_vec_i32_is_empty
);
register_symbol!(
    "rayzor_vec_i32_clear",
    crate::generic_vec::rayzor_vec_i32_clear
);
register_symbol!(
    "rayzor_vec_i32_first",
    crate::generic_vec::rayzor_vec_i32_first
);
register_symbol!(
    "rayzor_vec_i32_last",
    crate::generic_vec::rayzor_vec_i32_last
);
register_symbol!(
    "rayzor_vec_i32_sort",
    crate::generic_vec::rayzor_vec_i32_sort
);
register_symbol!(
    "rayzor_vec_i32_sort_by",
    crate::generic_vec::rayzor_vec_i32_sort_by
);
register_symbol!(
    "rayzor_vec_i32_free",
    crate::generic_vec::rayzor_vec_i32_free
);

// Vec<Int64> -> VecI64
register_symbol!("rayzor_vec_i64_new", crate::generic_vec::rayzor_vec_i64_new);
register_symbol!(
    "rayzor_vec_i64_push",
    crate::generic_vec::rayzor_vec_i64_push
);
register_symbol!("rayzor_vec_i64_pop", crate::generic_vec::rayzor_vec_i64_pop);
register_symbol!("rayzor_vec_i64_get", crate::generic_vec::rayzor_vec_i64_get);
register_symbol!("rayzor_vec_i64_set", crate::generic_vec::rayzor_vec_i64_set);
register_symbol!("rayzor_vec_i64_len", crate::generic_vec::rayzor_vec_i64_len);
register_symbol!(
    "rayzor_vec_i64_is_empty",
    crate::generic_vec::rayzor_vec_i64_is_empty
);
register_symbol!(
    "rayzor_vec_i64_clear",
    crate::generic_vec::rayzor_vec_i64_clear
);
register_symbol!(
    "rayzor_vec_i64_first",
    crate::generic_vec::rayzor_vec_i64_first
);
register_symbol!(
    "rayzor_vec_i64_last",
    crate::generic_vec::rayzor_vec_i64_last
);
register_symbol!(
    "rayzor_vec_i64_free",
    crate::generic_vec::rayzor_vec_i64_free
);

// Vec<Float> -> VecF64
register_symbol!("rayzor_vec_f64_new", crate::generic_vec::rayzor_vec_f64_new);
register_symbol!(
    "rayzor_vec_f64_push",
    crate::generic_vec::rayzor_vec_f64_push
);
register_symbol!("rayzor_vec_f64_pop", crate::generic_vec::rayzor_vec_f64_pop);
register_symbol!("rayzor_vec_f64_get", crate::generic_vec::rayzor_vec_f64_get);
register_symbol!("rayzor_vec_f64_set", crate::generic_vec::rayzor_vec_f64_set);
register_symbol!("rayzor_vec_f64_len", crate::generic_vec::rayzor_vec_f64_len);
register_symbol!(
    "rayzor_vec_f64_is_empty",
    crate::generic_vec::rayzor_vec_f64_is_empty
);
register_symbol!(
    "rayzor_vec_f64_clear",
    crate::generic_vec::rayzor_vec_f64_clear
);
register_symbol!(
    "rayzor_vec_f64_first",
    crate::generic_vec::rayzor_vec_f64_first
);
register_symbol!(
    "rayzor_vec_f64_last",
    crate::generic_vec::rayzor_vec_f64_last
);
register_symbol!(
    "rayzor_vec_f64_sort",
    crate::generic_vec::rayzor_vec_f64_sort
);
register_symbol!(
    "rayzor_vec_f64_sort_by",
    crate::generic_vec::rayzor_vec_f64_sort_by
);
register_symbol!(
    "rayzor_vec_f64_free",
    crate::generic_vec::rayzor_vec_f64_free
);

// Vec<T> (reference types) -> VecPtr
register_symbol!("rayzor_vec_ptr_new", crate::generic_vec::rayzor_vec_ptr_new);
register_symbol!(
    "rayzor_vec_ptr_set_element_descriptor",
    crate::generic_vec::rayzor_vec_ptr_set_element_descriptor
);
register_symbol!(
    "rayzor_vec_ptr_push",
    crate::generic_vec::rayzor_vec_ptr_push
);
register_symbol!("rayzor_vec_ptr_pop", crate::generic_vec::rayzor_vec_ptr_pop);
register_symbol!("rayzor_vec_ptr_get", crate::generic_vec::rayzor_vec_ptr_get);
register_symbol!("rayzor_vec_ptr_set", crate::generic_vec::rayzor_vec_ptr_set);
register_symbol!("rayzor_vec_ptr_len", crate::generic_vec::rayzor_vec_ptr_len);
register_symbol!(
    "rayzor_vec_ptr_is_empty",
    crate::generic_vec::rayzor_vec_ptr_is_empty
);
register_symbol!(
    "rayzor_vec_ptr_clear",
    crate::generic_vec::rayzor_vec_ptr_clear
);
register_symbol!(
    "rayzor_vec_ptr_first",
    crate::generic_vec::rayzor_vec_ptr_first
);
register_symbol!(
    "rayzor_vec_ptr_last",
    crate::generic_vec::rayzor_vec_ptr_last
);
register_symbol!(
    "rayzor_vec_ptr_sort_by",
    crate::generic_vec::rayzor_vec_ptr_sort_by
);
register_symbol!(
    "rayzor_vec_ptr_free",
    crate::generic_vec::rayzor_vec_ptr_free
);

// Vec<Bool> -> VecBool
register_symbol!(
    "rayzor_vec_bool_new",
    crate::generic_vec::rayzor_vec_bool_new
);
register_symbol!(
    "rayzor_vec_bool_push",
    crate::generic_vec::rayzor_vec_bool_push
);
register_symbol!(
    "rayzor_vec_bool_pop",
    crate::generic_vec::rayzor_vec_bool_pop
);
register_symbol!(
    "rayzor_vec_bool_get",
    crate::generic_vec::rayzor_vec_bool_get
);
register_symbol!(
    "rayzor_vec_bool_set",
    crate::generic_vec::rayzor_vec_bool_set
);
register_symbol!(
    "rayzor_vec_bool_len",
    crate::generic_vec::rayzor_vec_bool_len
);
register_symbol!(
    "rayzor_vec_bool_is_empty",
    crate::generic_vec::rayzor_vec_bool_is_empty
);
register_symbol!(
    "rayzor_vec_bool_clear",
    crate::generic_vec::rayzor_vec_bool_clear
);
register_symbol!(
    "rayzor_vec_bool_free",
    crate::generic_vec::rayzor_vec_bool_free
);

// ============================================================================
// Anonymous Object Functions (Arc-based, COW)
// ============================================================================
register_symbol!(
    "rayzor_ensure_shape",
    crate::anon_object::rayzor_ensure_shape
);
register_symbol!("rayzor_anon_new", crate::anon_object::rayzor_anon_new);
register_symbol!("rayzor_anon_clone", crate::anon_object::rayzor_anon_clone);
register_symbol!("rayzor_anon_drop", crate::anon_object::rayzor_anon_drop);
register_symbol!(
    "rayzor_anon_get_field_by_index",
    crate::anon_object::rayzor_anon_get_field_by_index
);
register_symbol!(
    "rayzor_anon_set_field_by_index",
    crate::anon_object::rayzor_anon_set_field_by_index
);
register_symbol!(
    "haxe_box_erased_ptr",
    crate::type_system::haxe_box_erased_ptr
);
register_symbol!(
    "rayzor_anon_get_struct_field",
    crate::anon_object::rayzor_anon_get_struct_field
);
register_symbol!(
    "rayzor_anon_set_struct_field",
    crate::anon_object::rayzor_anon_set_struct_field
);
register_symbol!(
    "rayzor_anon_has_field",
    crate::anon_object::rayzor_anon_has_field
);
register_symbol!(
    "rayzor_anon_get_field",
    crate::anon_object::rayzor_anon_get_field
);
register_symbol!(
    "rayzor_anon_set_field",
    crate::anon_object::rayzor_anon_set_field
);
register_symbol!(
    "rayzor_anon_delete_field",
    crate::anon_object::rayzor_anon_delete_field
);
register_symbol!("rayzor_anon_fields", crate::anon_object::rayzor_anon_fields);
register_symbol!("rayzor_anon_copy", crate::anon_object::rayzor_anon_copy);
register_symbol!(
    "rayzor_register_shape",
    crate::anon_object::rayzor_register_shape
);

// ============================================================================
// Reflect + Type API
// ============================================================================
register_symbol!(
    "haxe_reflect_has_field",
    crate::reflect::haxe_reflect_has_field
);
register_symbol!("haxe_reflect_field", crate::reflect::haxe_reflect_field);
register_symbol!(
    "haxe_reflect_field_typed",
    crate::reflect::haxe_reflect_field_typed
);
register_symbol!("haxe_dynamic_field", crate::reflect::haxe_dynamic_field);
register_symbol!("haxe_unbox_if_tag", crate::type_system::haxe_unbox_if_tag);
register_symbol!(
    "haxe_word_from_dynamic",
    crate::erased_word::haxe_word_from_dynamic
);
register_symbol!(
    "haxe_scalar_or_addr_word",
    crate::erased_word::haxe_scalar_or_addr_word
);
register_symbol!(
    "haxe_dynamic_to_word_slot",
    crate::erased_word::haxe_dynamic_to_word_slot
);
register_symbol!(
    "haxe_word_to_dynamic",
    crate::erased_word::haxe_word_to_dynamic
);
register_symbol!(
    "haxe_word_open_reference",
    crate::erased_word::haxe_word_open_reference
);
register_symbol!(
    "haxe_word_open_interface",
    crate::erased_word::haxe_word_open_interface
);
register_symbol!("haxe_word_from_int", crate::erased_word::haxe_word_from_int);
register_symbol!(
    "haxe_word_from_float",
    crate::erased_word::haxe_word_from_float
);
register_symbol!(
    "haxe_word_from_bool",
    crate::erased_word::haxe_word_from_bool
);
register_symbol!("haxe_word_to_int", crate::erased_word::haxe_word_to_int);
register_symbol!("haxe_word_to_float", crate::erased_word::haxe_word_to_float);
register_symbol!("haxe_word_to_bool", crate::erased_word::haxe_word_to_bool);
register_symbol!("haxe_dynamic_tag", crate::type_system::haxe_dynamic_tag);
register_symbol!(
    "haxe_iter_handle_from_dynamic",
    crate::type_system::haxe_iter_handle_from_dynamic
);
register_symbol!(
    "haxe_reflect_set_field",
    crate::reflect::haxe_reflect_set_field
);
register_symbol!(
    "haxe_reflect_delete_field",
    crate::reflect::haxe_reflect_delete_field
);
register_symbol!("haxe_reflect_fields", crate::reflect::haxe_reflect_fields);
register_symbol!(
    "haxe_reflect_is_object",
    crate::reflect::haxe_reflect_is_object
);
register_symbol!(
    "haxe_reflect_is_function",
    crate::reflect::haxe_reflect_is_function
);
register_symbol!("haxe_reflect_copy", crate::reflect::haxe_reflect_copy);
register_symbol!(
    "haxe_reflect_compare_methods",
    crate::reflect::haxe_reflect_compare_methods
);
register_symbol!("haxe_reflect_compare", crate::reflect::haxe_reflect_compare);
register_symbol!(
    "haxe_reflect_compare_typed",
    crate::reflect::haxe_reflect_compare_typed
);
register_symbol!(
    "haxe_reflect_is_enum_value",
    crate::reflect::haxe_reflect_is_enum_value
);
register_symbol!("haxe_type_typeof", crate::reflect::haxe_type_typeof);
register_symbol!(
    "haxe_type_typeof_value",
    crate::reflect::haxe_type_typeof_value
);
register_symbol!(
    "haxe_type_typeof_int64",
    crate::reflect::haxe_type_typeof_int64
);
register_symbol!(
    "haxe_trace_value_type",
    crate::reflect::haxe_trace_value_type
);
register_symbol!(
    "haxe_string_from_value_type",
    crate::reflect::haxe_string_from_value_type
);

// ============================================================================
// JSON (native parse/stringify)
// ============================================================================
register_symbol!("haxe_json_parse", crate::json::haxe_json_parse);
register_symbol!("haxe_json_stringify", crate::json::haxe_json_stringify);
register_symbol!(
    "haxe_json_stringify_pretty",
    crate::json::haxe_json_stringify_pretty
);

// ============================================================================
// Class Virtual Method Dispatch (Vtable)
// ============================================================================
register_symbol!("haxe_vtable_init", crate::type_system::haxe_vtable_init);
register_symbol!(
    "haxe_vtable_set_slot",
    crate::type_system::haxe_vtable_set_slot
);
register_symbol!("haxe_vtable_lookup", crate::type_system::haxe_vtable_lookup);
register_symbol!(
    "haxe_vtable_lookup_in",
    crate::type_system::haxe_vtable_lookup_in
);
register_symbol!(
    "haxe_iface_vtable_set_slot",
    crate::type_system::haxe_iface_vtable_set_slot
);
register_symbol!(
    "haxe_iface_fat_ptr_build",
    crate::type_system::haxe_iface_fat_ptr_build
);

// ============================================================================
// Memory Allocation (libc malloc/free for heap allocations)
// ============================================================================
// Compiled code's object allocation and release. Both must move together:
// handing a pooled block to libc free corrupts the heap, and the pool's free
// passes non-pool pointers straight through, so this pairing stays correct for
// memory from either allocator.
register_symbol!("malloc", crate::object_pool::rayzor_object_alloc);
register_symbol!("free", crate::object_pool::rayzor_object_free);
register_symbol!("rayzor_pool_served", crate::object_pool::rayzor_pool_served);

// ============================================================================
// Global Variable Storage (for static class fields)
// ============================================================================
register_symbol!("rayzor_global_store", crate::rayzor_global_store);
register_symbol!("rayzor_global_load", crate::rayzor_global_load);
register_symbol!("rayzor_global_slot", crate::rayzor_global_slot);
register_symbol!(
    "rayzor_uncompiled_function",
    crate::rayzor_uncompiled_function
);

// ============================================================================
// Tracked Heap Allocator (Rust allocator with double-free protection)
// ============================================================================
register_symbol!("rayzor_tracked_alloc", crate::rayzor_tracked_alloc);
register_symbol!("rayzor_tracked_realloc", crate::rayzor_tracked_realloc);
register_symbol!("rayzor_tracked_free", crate::rayzor_tracked_free);

// ============================================================================
// Runtime Panic Helpers
// ============================================================================
register_symbol!(
    "rayzor_panic_use_after_move",
    crate::rayzor_panic_use_after_move
);

// ============================================================================
// CString Runtime (rayzor.CString — null-terminated C string interop)
// ============================================================================
register_symbol!(
    "rayzor_cstring_from",
    crate::cstring_runtime::rayzor_cstring_from
);
register_symbol!(
    "rayzor_cstring_to_string",
    crate::cstring_runtime::rayzor_cstring_to_string
);
register_symbol!(
    "rayzor_cstring_free",
    crate::cstring_runtime::rayzor_cstring_free
);

// ============================================================================
// CPU Topology + thread affinity (rayzor.concurrent.CpuTopology)
// ============================================================================
register_symbol!(
    "rayzor_topology_multi_node",
    crate::topology::rayzor_topology_multi_node
);
register_symbol!(
    "rayzor_topology_node_count",
    crate::topology::rayzor_topology_node_count
);
register_symbol!(
    "rayzor_topology_cpu_count",
    crate::topology::rayzor_topology_cpu_count
);
register_symbol!(
    "rayzor_topology_perf_core_count",
    crate::topology::rayzor_topology_perf_core_count
);
register_symbol!(
    "rayzor_pool_relax_default",
    crate::topology::rayzor_pool_relax_default
);
register_symbol!(
    "rayzor_pool_spin_default",
    crate::topology::rayzor_pool_spin_default
);
register_symbol!(
    "rayzor_topology_cpu_to_node",
    crate::topology::rayzor_topology_cpu_to_node
);
register_symbol!(
    "rayzor_topology_node_cpus",
    crate::topology::rayzor_topology_node_cpus
);
register_symbol!(
    "rayzor_topology_bind_to_node",
    crate::topology::rayzor_topology_bind_to_node
);
register_symbol!(
    "rayzor_topology_bind_performance",
    crate::topology::rayzor_topology_bind_performance
);
register_symbol!(
    "rayzor_topology_unbind",
    crate::topology::rayzor_topology_unbind
);

// ============================================================================
// Exception Handling (setjmp/longjmp)
// ============================================================================
// Register the CRT entry directly: a wrapper would save an already-returned frame.
register_symbol!("_setjmp", crate::exception::_setjmp);
register_symbol!(
    "rayzor_exception_push_handler",
    crate::exception::rayzor_exception_push_handler
);
register_symbol!(
    "rayzor_exception_pop_handler",
    crate::exception::rayzor_exception_pop_handler
);
register_symbol!("rayzor_throw", crate::exception::rayzor_throw);
register_symbol!("rayzor_null_access", crate::exception::rayzor_null_access);
register_symbol!("rayzor_has_handler", crate::exception::rayzor_has_handler);
register_symbol!("rayzor_throw_typed", crate::exception::rayzor_throw_typed);
register_symbol!(
    "rayzor_get_exception",
    crate::exception::rayzor_get_exception
);
register_symbol!(
    "rayzor_get_exception_type_id",
    crate::exception::rayzor_get_exception_type_id
);
register_symbol!(
    "rayzor_exception_as_dynamic",
    crate::exception::rayzor_exception_as_dynamic
);
register_symbol!(
    "rayzor_anon_iterable_iterator",
    crate::iter_handle::rayzor_anon_iterable_iterator
);
register_symbol!(
    "rayzor_iter_value_has_next",
    crate::iter_handle::rayzor_iter_value_has_next
);
register_symbol!(
    "rayzor_iter_value_next",
    crate::iter_handle::rayzor_iter_value_next
);
register_symbol!(
    "rayzor_iter_value_next_int",
    crate::iter_handle::rayzor_iter_value_next_int
);
register_symbol!(
    "rayzor_iter_value_next_int64",
    crate::iter_handle::rayzor_iter_value_next_int64
);
register_symbol!(
    "rayzor_iter_value_next_float",
    crate::iter_handle::rayzor_iter_value_next_float
);
register_symbol!(
    "rayzor_iter_value_next_bool",
    crate::iter_handle::rayzor_iter_value_next_bool
);
register_symbol!(
    "rayzor_exception_type_matches",
    crate::exception::rayzor_exception_type_matches
);

// ============================================================================
// NativeStackTrace (haxe.NativeStackTrace — Rust backtrace capture)
// ============================================================================
register_symbol!(
    "rayzor_native_stack_trace_save_stack",
    crate::native_stack_trace::rayzor_native_stack_trace_save_stack
);
register_symbol!(
    "rayzor_native_stack_trace_call_stack",
    crate::native_stack_trace::rayzor_native_stack_trace_call_stack
);
register_symbol!(
    "rayzor_native_stack_trace_exception_stack",
    crate::native_stack_trace::rayzor_native_stack_trace_exception_stack
);
register_symbol!(
    "rayzor_native_stack_trace_to_haxe",
    crate::native_stack_trace::rayzor_native_stack_trace_to_haxe
);
register_symbol!(
    "rayzor_register_function_source",
    crate::native_stack_trace::rayzor_register_function_source
);
register_symbol!(
    "rayzor_set_stack_traces_enabled",
    crate::native_stack_trace::rayzor_set_stack_traces_enabled
);
register_symbol!(
    "rayzor_push_call_frame",
    crate::native_stack_trace::rayzor_push_call_frame
);
register_symbol!(
    "rayzor_push_call_frame_at",
    crate::native_stack_trace::rayzor_push_call_frame_at
);
register_symbol!(
    "rayzor_pop_call_frame",
    crate::native_stack_trace::rayzor_pop_call_frame
);
register_symbol!(
    "rayzor_update_call_frame_location",
    crate::native_stack_trace::rayzor_update_call_frame_location
);

// ============================================================================
// EReg Functions (Regular Expressions)
// ============================================================================
register_symbol!("haxe_ereg_new", crate::ereg::haxe_ereg_new);
register_symbol!("haxe_ereg_match", crate::ereg::haxe_ereg_match);
register_symbol!("haxe_ereg_matched", crate::ereg::haxe_ereg_matched);
register_symbol!(
    "haxe_ereg_matched_left",
    crate::ereg::haxe_ereg_matched_left
);
register_symbol!(
    "haxe_ereg_matched_right",
    crate::ereg::haxe_ereg_matched_right
);
register_symbol!("haxe_ereg_matched_pos", crate::ereg::haxe_ereg_matched_pos);
register_symbol!(
    "haxe_ereg_matched_pos_anon",
    crate::ereg::haxe_ereg_matched_pos_anon
);
register_symbol!("haxe_ereg_match_sub", crate::ereg::haxe_ereg_match_sub);
register_symbol!("haxe_ereg_split", crate::ereg::haxe_ereg_split);
register_symbol!("haxe_ereg_replace", crate::ereg::haxe_ereg_replace);
register_symbol!("haxe_ereg_map", crate::ereg::haxe_ereg_map);
register_symbol!("haxe_ereg_escape", crate::ereg::haxe_ereg_escape);

// ============================================================================
// DEFLATE Compression (haxe.zip.Compress / Uncompress)
// ============================================================================
register_symbol!("rayzor_compress_new", crate::compress::rayzor_compress_new);
register_symbol!(
    "rayzor_compress_execute",
    crate::compress::rayzor_compress_execute
);
register_symbol!(
    "rayzor_compress_set_flush",
    crate::compress::rayzor_compress_set_flush
);
register_symbol!(
    "rayzor_compress_close",
    crate::compress::rayzor_compress_close
);
register_symbol!("rayzor_compress_run", crate::compress::rayzor_compress_run);
register_symbol!(
    "rayzor_uncompress_new",
    crate::compress::rayzor_uncompress_new
);
register_symbol!(
    "rayzor_uncompress_execute",
    crate::compress::rayzor_uncompress_execute
);
register_symbol!(
    "rayzor_uncompress_set_flush",
    crate::compress::rayzor_uncompress_set_flush
);
register_symbol!(
    "rayzor_uncompress_close",
    crate::compress::rayzor_uncompress_close
);

// ============================================================================
// SSL/TLS (sys.ssl.Socket, Certificate, Key, Digest)
// ============================================================================
// Socket
register_symbol!("rayzor_ssl_socket_new", crate::ssl::rayzor_ssl_socket_new);
register_symbol!(
    "rayzor_ssl_socket_connect",
    crate::ssl::rayzor_ssl_socket_connect
);
register_symbol!(
    "rayzor_ssl_socket_handshake",
    crate::ssl::rayzor_ssl_socket_handshake
);
register_symbol!(
    "rayzor_ssl_socket_set_hostname",
    crate::ssl::rayzor_ssl_socket_set_hostname
);
register_symbol!(
    "rayzor_ssl_socket_set_ca",
    crate::ssl::rayzor_ssl_socket_set_ca
);
register_symbol!(
    "rayzor_ssl_socket_set_certificate",
    crate::ssl::rayzor_ssl_socket_set_certificate
);
register_symbol!(
    "rayzor_ssl_socket_peer_certificate",
    crate::ssl::rayzor_ssl_socket_peer_certificate
);
register_symbol!("rayzor_ssl_socket_read", crate::ssl::rayzor_ssl_socket_read);
register_symbol!(
    "rayzor_ssl_socket_write",
    crate::ssl::rayzor_ssl_socket_write
);
register_symbol!(
    "rayzor_ssl_socket_close",
    crate::ssl::rayzor_ssl_socket_close
);
register_symbol!(
    "rayzor_ssl_socket_set_blocking",
    crate::ssl::rayzor_ssl_socket_set_blocking
);
register_symbol!(
    "rayzor_ssl_socket_set_timeout",
    crate::ssl::rayzor_ssl_socket_set_timeout
);
register_symbol!(
    "rayzor_ssl_socket_get_input",
    crate::ssl::rayzor_ssl_socket_get_input
);
register_symbol!(
    "rayzor_ssl_socket_get_output",
    crate::ssl::rayzor_ssl_socket_get_output
);
register_symbol!(
    "rayzor_ssl_socket_shutdown",
    crate::ssl::rayzor_ssl_socket_shutdown
);
register_symbol!(
    "rayzor_ssl_socket_set_fast_send",
    crate::ssl::rayzor_ssl_socket_set_fast_send
);
register_symbol!(
    "rayzor_ssl_socket_read_byte",
    crate::ssl::rayzor_ssl_socket_read_byte
);
register_symbol!(
    "rayzor_ssl_socket_read_bytes",
    crate::ssl::rayzor_ssl_socket_read_bytes
);
register_symbol!(
    "rayzor_ssl_socket_write_byte",
    crate::ssl::rayzor_ssl_socket_write_byte
);
register_symbol!(
    "rayzor_ssl_socket_write_bytes",
    crate::ssl::rayzor_ssl_socket_write_bytes
);
register_symbol!(
    "rayzor_ssl_socket_write_string",
    crate::ssl::rayzor_ssl_socket_write_string
);
register_symbol!(
    "rayzor_ssl_socket_flush",
    crate::ssl::rayzor_ssl_socket_flush
);
// Certificate
register_symbol!(
    "rayzor_ssl_cert_load_file",
    crate::ssl::rayzor_ssl_cert_load_file
);
register_symbol!(
    "rayzor_ssl_cert_load_path",
    crate::ssl::rayzor_ssl_cert_load_path
);
register_symbol!(
    "rayzor_ssl_cert_from_string",
    crate::ssl::rayzor_ssl_cert_from_string
);
register_symbol!(
    "rayzor_ssl_cert_load_defaults",
    crate::ssl::rayzor_ssl_cert_load_defaults
);
register_symbol!(
    "rayzor_ssl_cert_common_name",
    crate::ssl::rayzor_ssl_cert_common_name
);
register_symbol!(
    "rayzor_ssl_cert_alt_names",
    crate::ssl::rayzor_ssl_cert_alt_names
);
register_symbol!(
    "rayzor_ssl_cert_not_before",
    crate::ssl::rayzor_ssl_cert_not_before
);
register_symbol!(
    "rayzor_ssl_cert_not_after",
    crate::ssl::rayzor_ssl_cert_not_after
);
register_symbol!(
    "rayzor_ssl_cert_subject",
    crate::ssl::rayzor_ssl_cert_subject
);
register_symbol!("rayzor_ssl_cert_issuer", crate::ssl::rayzor_ssl_cert_issuer);
register_symbol!("rayzor_ssl_cert_next", crate::ssl::rayzor_ssl_cert_next);
register_symbol!("rayzor_ssl_cert_add", crate::ssl::rayzor_ssl_cert_add);
register_symbol!(
    "rayzor_ssl_cert_add_der",
    crate::ssl::rayzor_ssl_cert_add_der
);
// Key
register_symbol!(
    "rayzor_ssl_key_load_file",
    crate::ssl::rayzor_ssl_key_load_file
);
register_symbol!(
    "rayzor_ssl_key_read_pem",
    crate::ssl::rayzor_ssl_key_read_pem
);
register_symbol!(
    "rayzor_ssl_key_read_der",
    crate::ssl::rayzor_ssl_key_read_der
);
// Digest
register_symbol!("rayzor_ssl_digest_make", crate::ssl::rayzor_ssl_digest_make);
register_symbol!("rayzor_ssl_digest_sign", crate::ssl::rayzor_ssl_digest_sign);
register_symbol!(
    "rayzor_ssl_digest_verify",
    crate::ssl::rayzor_ssl_digest_verify
);

// ============================================================================
// TinyCC Runtime API (rayzor.runtime.CC) — registered above

/// Rayzor Runtime Plugin
pub struct RayzorRuntimePlugin;

impl RayzorRuntimePlugin {
    pub fn new() -> Self {
        RayzorRuntimePlugin
    }
}

impl Default for RayzorRuntimePlugin {
    fn default() -> Self {
        Self::new()
    }
}

/// Get the runtime plugin instance
pub fn get_plugin() -> Box<dyn rayzor_plugin::RuntimePlugin> {
    // Register builtin shapes used by compiler-generated MIR wrappers
    crate::anon_object::register_builtin_shapes();
    Box::new(RayzorRuntimePlugin)
}

// Note: We manually implement RuntimePlugin instead of using proc macros
// to avoid the complexity of creating a separate proc-macro crate for now

impl rayzor_plugin::RuntimePlugin for RayzorRuntimePlugin {
    fn name(&self) -> &str {
        "rayzor_runtime"
    }

    fn runtime_symbols(&self) -> Vec<(&'static str, *const u8)> {
        inventory::iter::<RuntimeSymbol>
            .into_iter()
            .map(|sym| (sym.name, sym.ptr.as_ptr()))
            .collect()
    }
}

register_symbol!("haxe_meta_get_type", crate::type_system::haxe_meta_get_type);
register_symbol!(
    "haxe_meta_get_fields",
    crate::type_system::haxe_meta_get_fields
);
register_symbol!(
    "haxe_meta_get_statics",
    crate::type_system::haxe_meta_get_statics
);

// Emitted by the compiler; a backend given only this inventory (the benchmark
// runner's tiered backend) cannot bind a symbol that is missing here, and a
// function that names one silently never leaves the interpreter.
register_symbol!("haxe_bytes_get_data", crate::haxe_sys::haxe_bytes_get_data);
register_symbol!(
    "haxe_bytes_of_int_array",
    crate::haxe_sys::haxe_bytes_of_int_array
);
register_symbol!(
    "haxe_channel_unbox_erased",
    crate::type_system::haxe_channel_unbox_erased
);
register_symbol!(
    "haxe_channel_unbox_try",
    crate::type_system::haxe_channel_unbox_try
);
register_symbol!(
    "haxe_dynamic_is_null",
    crate::type_system::haxe_dynamic_is_null
);
register_symbol!(
    "haxe_dynamic_truthy",
    crate::type_system::haxe_dynamic_truthy
);
register_symbol!("haxe_dynamic_arith", crate::type_system::haxe_dynamic_arith);
register_symbol!("haxe_dynamic_order", crate::type_system::haxe_dynamic_order);
register_symbol!(
    "haxe_dynamic_to_slot",
    crate::closure_entries::haxe_dynamic_to_slot
);
register_symbol!("haxe_iface_value", crate::type_system::haxe_iface_value);
register_symbol!(
    "haxe_reflect_slot_word",
    crate::type_system::haxe_reflect_slot_word
);
register_symbol!(
    "haxe_dynamic_to_f64",
    crate::closure_entries::haxe_dynamic_to_f64
);
register_symbol!(
    "haxe_closure_register_entries",
    crate::closure_entries::haxe_closure_register_entries
);
register_symbol!(
    "haxe_closure_register_bound_thunk",
    crate::closure_entries::haxe_closure_register_bound_thunk
);
register_symbol!(
    "haxe_register_static_field",
    crate::reflect::haxe_register_static_field
);
register_symbol!(
    "haxe_reflect_get_property",
    crate::reflect::haxe_reflect_get_property
);
register_symbol!(
    "haxe_reflect_set_property",
    crate::reflect::haxe_reflect_set_property
);
register_symbol!(
    "haxe_closure_register_packed_entry",
    crate::closure_entries::haxe_closure_register_packed_entry
);
register_symbol!(
    "haxe_closure_alias_code",
    crate::closure_entries::haxe_closure_alias_code
);
register_symbol!(
    "haxe_register_method",
    crate::closure_entries::haxe_register_method
);
register_symbol!(
    "haxe_closure_slot_view",
    crate::closure_entries::haxe_closure_slot_view
);
register_symbol!(
    "haxe_closure_dynamic_view",
    crate::closure_entries::haxe_closure_dynamic_view
);
register_symbol!(
    "haxe_closure_word_view",
    crate::closure_entries::haxe_closure_word_view
);
register_symbol!(
    "haxe_closure_view_code",
    crate::closure_entries::haxe_closure_view_code
);
register_symbol!(
    "haxe_array_mark_elem_kind",
    crate::haxe_array::haxe_array_mark_elem_kind
);
register_symbol!(
    "haxe_closure_register_word_entry",
    crate::closure_entries::haxe_closure_register_word_entry
);
register_symbol!(
    "haxe_call_method_dynamic",
    crate::closure_entries::haxe_call_method_dynamic
);
register_symbol!(
    "haxe_reflect_make_var_args",
    crate::closure_entries::haxe_reflect_make_var_args
);
register_symbol!(
    "haxe_closure_is_varargs",
    crate::closure_entries::haxe_closure_is_varargs
);
register_symbol!(
    "haxe_closure_typed_view",
    crate::closure_entries::haxe_closure_typed_view
);
register_symbol!(
    "haxe_closure_equals",
    crate::closure_entries::haxe_closure_equals
);
register_symbol!(
    "haxe_array_function_index_of",
    crate::haxe_array::haxe_array_function_index_of
);
register_symbol!(
    "haxe_array_dynamic_index_of",
    crate::haxe_array::haxe_array_dynamic_index_of
);
register_symbol!(
    "haxe_checked_cast_object",
    crate::type_system::haxe_checked_cast_object
);
register_symbol!(
    "haxe_checked_cast_dynamic",
    crate::type_system::haxe_checked_cast_dynamic
);
register_symbol!(
    "haxe_array_from_dynamic_args",
    crate::closure_entries::haxe_array_from_dynamic_args
);
register_symbol!("rayzor_mem_prefetch", crate::haxe_sys::rayzor_mem_prefetch);
register_symbol!(
    "haxe_enum_to_string",
    crate::type_system::haxe_enum_to_string
);
register_symbol!(
    "haxe_enum_to_string_boxed",
    crate::type_system::haxe_enum_to_string_boxed
);
register_symbol!("haxe_null_float_eq", crate::type_system::haxe_null_float_eq);
register_symbol!("haxe_null_int_eq", crate::type_system::haxe_null_int_eq);
register_symbol!(
    "haxe_null_null_eq_float",
    crate::type_system::haxe_null_null_eq_float
);
register_symbol!(
    "haxe_null_null_eq_int",
    crate::type_system::haxe_null_null_eq_int
);
register_symbol!(
    "haxe_string_concat_ptr",
    crate::string::haxe_string_concat_ptr
);
register_symbol!(
    "haxe_type_register_to_string",
    crate::type_system::haxe_type_register_to_string
);
register_symbol!(
    "rayzor_mem_release_free_pages",
    crate::haxe_sys::rayzor_mem_release_free_pages
);

#[cfg(test)]
mod tests {
    use super::RuntimeSymbol;
    use std::collections::HashSet;
    use std::path::Path;

    /// Exports the compiler never names; they stay out of the inventory.
    const HOST_ONLY: &[&str] = &[
        "haxe_array_iterator_has_next",
        "haxe_array_iterator_new",
        "haxe_array_iterator_next",
        "haxe_array_kv_iterator_has_next",
        "haxe_array_kv_iterator_new",
        "haxe_array_kv_iterator_next",
        "haxe_box_cstring_ptr",
        "haxe_bytes_sub_i64",
        "haxe_string_concat_sret",
        "haxe_string_split",
        "haxe_vec_capacity",
        "haxe_vec_clear",
        "haxe_vec_free",
        "haxe_vec_get",
        "haxe_vec_len",
        "haxe_vec_new",
        "haxe_vec_push",
        "haxe_vec_reserve",
        "haxe_vec_set",
        "rayzor_dump_alloc_graph",
        "rayzor_dump_alloc_stats",
        "rayzor_free",
        "rayzor_jit_cleanup",
        "rayzor_malloc",
        "rayzor_object_alloc",
        "rayzor_object_free",
        "rayzor_profile_start",
        "rayzor_profile_stop",
        "rayzor_realloc",
        "rayzor_set_trace_enabled",
        "rayzor_set_trace_prefix",
        "sys_mutex_new",
    ];

    fn collect_exports(dir: &Path, out: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                collect_exports(&path, out);
                continue;
            }
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let src = std::fs::read_to_string(&path).unwrap();
            let lines: Vec<&str> = src.lines().collect();
            for (i, line) in lines.iter().enumerate() {
                let Some(at) = line.find("extern \"C\" fn ") else {
                    continue;
                };
                if !line.trim_start().starts_with("pub") {
                    continue;
                }
                let exported = lines[i.saturating_sub(3)..i]
                    .iter()
                    .any(|l| l.contains("no_mangle"));
                if !exported {
                    continue;
                }
                let name: String = line[at + "extern \"C\" fn ".len()..]
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                out.push(name);
            }
        }
    }

    /// Windows resolves JIT symbols from this inventory alone, with no
    /// process-symbol fallback, so every export must be registered.
    #[test]
    fn every_export_is_registered() {
        let registered: HashSet<&str> = inventory::iter::<RuntimeSymbol>
            .into_iter()
            .map(|s| s.name)
            .collect();
        let mut exports = Vec::new();
        collect_exports(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
            &mut exports,
        );
        assert!(exports.len() > 100, "export scan found too few symbols");
        let missing: Vec<&String> = exports
            .iter()
            .filter(|n| !registered.contains(n.as_str()) && !HOST_ONLY.contains(&n.as_str()))
            // Registered only when the feature compiles them in.
            .filter(|n| cfg!(feature = "tcc-runtime") || !n.starts_with("rayzor_tcc_"))
            .collect();
        assert!(
            missing.is_empty(),
            "unregistered runtime exports: {missing:?}"
        );
    }
}
