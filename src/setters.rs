//! The `with_*` setters of the configuration structs.

/// Implement one `with_*` setter per listed field.
///
/// The configuration structs are `#[non_exhaustive]`, so other crates cannot
/// write them as struct literals. The setters keep a changed configuration a
/// single expression: `WangConfig::default().with_fan_out(5)`.
macro_rules! impl_setters {
    ($config:ident { $($setter:ident => $field:ident: $ty:ty),+ $(,)? }) => {
        impl $config {
            $(
                #[doc = concat!(
                    "Return the configuration with [`",
                    stringify!($field),
                    "`](field@Self::",
                    stringify!($field),
                    ") set."
                )]
                #[must_use]
                pub const fn $setter(mut self, $field: $ty) -> Self {
                    self.$field = $field;
                    self
                }
            )+
        }
    };
}

pub(crate) use impl_setters;
