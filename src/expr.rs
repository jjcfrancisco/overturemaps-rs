//! Declarative column [`Filter`] expressions and custom [`RecordBatch`] predicates.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::HashSet;
use std::fmt;
use std::ops::Not;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, LargeStringArray, PrimitiveArray, RecordBatch,
    StringArray, StringViewArray,
};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::compute::cast;
use arrow::compute::kernels::boolean::{and_kleene, not, or_kleene};
use arrow::compute::kernels::cmp::{eq, gt, gt_eq, lt, lt_eq, neq};
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Field, Int8Type, Int16Type, Int32Type, Int64Type, Schema,
    UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow::error::ArrowError;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowPredicate, ArrowPredicateFn};
use parquet::file::metadata::RowGroupMetaData;
use parquet::file::statistics::Statistics;
use parquet::schema::types::SchemaDescriptor;

use crate::filter::{drop_nulls, leaf_index, leaf_range, projection_mask};
use crate::{Error, OvertureType, Result};

/// Reference a column by name when building a [`Filter`].
///
/// Use a top-level column name (`"subtype"`, `"height"`) or a dotted struct
/// path (`"names.primary"`, `"bbox.xmin"`).
///
/// ```
/// use overturemaps::col;
///
/// let filter = col("subtype")
///     .eq("road")
///     .and(col("class").in_list(["motorway", "primary"]));
/// # let _ = filter;
/// ```
pub fn col(name: impl Into<String>) -> Column {
    Column { name: name.into() }
}

/// A column reference used to construct a [`Filter`].
///
/// Created with [`col`] or [`Filter::column`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Column {
    name: String,
}

impl Column {
    /// Column name or dotted struct path.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Match rows where the column equals `value`.
    pub fn eq(self, value: impl Into<Scalar>) -> Filter {
        Filter(FilterExpr::Cmp {
            column: self.name,
            op: CmpOp::Eq,
            value: value.into(),
        })
    }

    /// Match rows where the column does not equal `value`. Null values do not match.
    pub fn ne(self, value: impl Into<Scalar>) -> Filter {
        Filter(FilterExpr::Cmp {
            column: self.name,
            op: CmpOp::Ne,
            value: value.into(),
        })
    }

    /// Match rows where the column is strictly less than `value`.
    pub fn lt(self, value: impl Into<Scalar>) -> Filter {
        Filter(FilterExpr::Cmp {
            column: self.name,
            op: CmpOp::Lt,
            value: value.into(),
        })
    }

    /// Match rows where the column is less than or equal to `value`.
    pub fn lte(self, value: impl Into<Scalar>) -> Filter {
        Filter(FilterExpr::Cmp {
            column: self.name,
            op: CmpOp::Lte,
            value: value.into(),
        })
    }

    /// Match rows where the column is strictly greater than `value`.
    pub fn gt(self, value: impl Into<Scalar>) -> Filter {
        Filter(FilterExpr::Cmp {
            column: self.name,
            op: CmpOp::Gt,
            value: value.into(),
        })
    }

    /// Match rows where the column is greater than or equal to `value`.
    pub fn gte(self, value: impl Into<Scalar>) -> Filter {
        Filter(FilterExpr::Cmp {
            column: self.name,
            op: CmpOp::Gte,
            value: value.into(),
        })
    }

    /// Match rows where the column equals any value in `values`.
    pub fn in_list<I, V>(self, values: I) -> Filter
    where
        I: IntoIterator<Item = V>,
        V: Into<Scalar>,
    {
        Filter(FilterExpr::InList {
            column: self.name,
            values: values.into_iter().map(Into::into).collect(),
        })
    }

    /// Match rows where the column (or an enclosing struct) is null.
    pub fn is_null(self) -> Filter {
        Filter(FilterExpr::IsNull {
            column: self.name,
            negated: false,
        })
    }

    /// Match rows where the column (and any enclosing struct) is not null.
    pub fn is_not_null(self) -> Filter {
        Filter(FilterExpr::IsNull {
            column: self.name,
            negated: true,
        })
    }
}

/// A scalar literal value used in a [`Filter`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Scalar {
    /// Boolean literal.
    Bool(bool),
    /// Signed 64-bit integer literal.
    Int64(i64),
    /// Unsigned 64-bit integer literal.
    UInt64(u64),
    /// 64-bit floating-point literal. `NaN` is rejected with [`Error::InvalidFilter`].
    Float64(f64),
    /// UTF-8 string literal.
    String(String),
}

impl From<bool> for Scalar {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl From<i8> for Scalar {
    fn from(v: i8) -> Self {
        Self::Int64(i64::from(v))
    }
}

impl From<i16> for Scalar {
    fn from(v: i16) -> Self {
        Self::Int64(i64::from(v))
    }
}

impl From<i32> for Scalar {
    fn from(v: i32) -> Self {
        Self::Int64(i64::from(v))
    }
}

impl From<i64> for Scalar {
    fn from(v: i64) -> Self {
        Self::Int64(v)
    }
}

impl From<isize> for Scalar {
    fn from(v: isize) -> Self {
        Self::Int64(v as i64)
    }
}

impl From<u8> for Scalar {
    fn from(v: u8) -> Self {
        Self::UInt64(u64::from(v))
    }
}

impl From<u16> for Scalar {
    fn from(v: u16) -> Self {
        Self::UInt64(u64::from(v))
    }
}

impl From<u32> for Scalar {
    fn from(v: u32) -> Self {
        Self::UInt64(u64::from(v))
    }
}

impl From<u64> for Scalar {
    fn from(v: u64) -> Self {
        Self::UInt64(v)
    }
}

impl From<usize> for Scalar {
    fn from(v: usize) -> Self {
        Self::UInt64(v as u64)
    }
}

impl From<f32> for Scalar {
    fn from(v: f32) -> Self {
        Self::Float64(f64::from(v))
    }
}

impl From<f64> for Scalar {
    fn from(v: f64) -> Self {
        Self::Float64(v)
    }
}

impl From<&str> for Scalar {
    fn from(v: &str) -> Self {
        Self::String(v.to_owned())
    }
}

impl From<String> for Scalar {
    fn from(v: String) -> Self {
        Self::String(v)
    }
}

impl From<&String> for Scalar {
    fn from(v: &String) -> Self {
        Self::String(v.clone())
    }
}

impl From<Cow<'_, str>> for Scalar {
    fn from(v: Cow<'_, str>) -> Self {
        Self::String(v.into_owned())
    }
}

impl Scalar {
    fn validate(&self) -> Result<()> {
        if matches!(self, Self::Float64(v) if v.is_nan()) {
            return Err(Error::InvalidFilter(
                "filter float value must not be NaN".into(),
            ));
        }
        Ok(())
    }

    fn type_name(&self) -> &'static str {
        match self {
            Self::Bool(_) => "bool",
            Self::Int64(_) | Self::UInt64(_) => "integer",
            Self::Float64(_) => "float",
            Self::String(_) => "string",
        }
    }
}

/// A row and row-group filter expression passed to [`Query::filter`](crate::Query::filter).
///
/// Build a filter starting from [`col`] (or [`Filter::column`]) and combine
/// conditions with [`Filter::and`], [`Filter::or`], and `!` ([`Not`]).
///
/// Filters follow SQL three-valued null semantics: comparisons against `NULL`
/// evaluate to unknown (so neither `col("x").eq(1)` nor `!col("x").eq(1)`
/// matches a null row), while [`Column::is_null`] and [`Column::is_not_null`]
/// test nullability directly.
///
/// Before reading rows, each filter is also evaluated against Parquet row-group
/// `min`/`max` and `null_count` statistics so non-matching row groups are
/// skipped without downloading their column chunks.
#[derive(Debug, Clone, PartialEq)]
pub struct Filter(FilterExpr);

impl Filter {
    /// Reference a column by name; equivalent to [`col`].
    pub fn column(name: impl Into<String>) -> Column {
        col(name)
    }

    /// Match rows that satisfy both `self` and `other`.
    pub fn and(self, other: Self) -> Self {
        Self(FilterExpr::And(Box::new(self.0), Box::new(other.0)))
    }

    /// Match rows that satisfy either `self` or `other`.
    pub fn or(self, other: Self) -> Self {
        Self(FilterExpr::Or(Box::new(self.0), Box::new(other.0)))
    }

    pub(crate) fn validate(&self) -> Result<()> {
        self.0.validate()
    }

    pub(crate) fn compile(
        &self,
        arrow_schema: &Schema,
        parquet_schema: &SchemaDescriptor,
        overture_type: OvertureType,
    ) -> Result<CompiledFilter> {
        let mut leaves = Vec::new();
        let root = self
            .0
            .compile(arrow_schema, parquet_schema, overture_type, &mut leaves)?;
        leaves.sort_unstable();
        leaves.dedup();
        Ok(CompiledFilter {
            root: Arc::new(root),
            leaves,
        })
    }
}

impl Not for Filter {
    type Output = Self;

    fn not(self) -> Self::Output {
        Self(FilterExpr::Not(Box::new(self.0)))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CmpOp {
    Eq,
    Ne,
    Lt,
    Lte,
    Gt,
    Gte,
}

#[derive(Debug, Clone, PartialEq)]
enum FilterExpr {
    Cmp {
        column: String,
        op: CmpOp,
        value: Scalar,
    },
    InList {
        column: String,
        values: Vec<Scalar>,
    },
    IsNull {
        column: String,
        negated: bool,
    },
    And(Box<FilterExpr>, Box<FilterExpr>),
    Or(Box<FilterExpr>, Box<FilterExpr>),
    Not(Box<FilterExpr>),
}

impl FilterExpr {
    fn validate(&self) -> Result<()> {
        match self {
            Self::Cmp { value, .. } => value.validate(),
            Self::InList { values, .. } => {
                for v in values {
                    v.validate()?;
                }
                Ok(())
            }
            Self::IsNull { .. } => Ok(()),
            Self::And(a, b) | Self::Or(a, b) => {
                a.validate()?;
                b.validate()
            }
            Self::Not(inner) => inner.validate(),
        }
    }

    fn compile(
        &self,
        arrow_schema: &Schema,
        parquet_schema: &SchemaDescriptor,
        overture_type: OvertureType,
        leaves: &mut Vec<usize>,
    ) -> Result<CompiledNode> {
        match self {
            Self::Cmp { column, op, value } => {
                value.validate()?;
                let resolved =
                    resolve_scalar_column(arrow_schema, parquet_schema, overture_type, column)?;
                leaves.push(resolved.leaf);
                let typed = coerce_scalar(column, &resolved.kind, value)?;
                Ok(CompiledNode::Cmp {
                    path: resolved.path,
                    leaf: resolved.leaf,
                    op: *op,
                    value: typed,
                })
            }
            Self::InList { column, values } => {
                for v in values {
                    v.validate()?;
                }
                let resolved =
                    resolve_scalar_column(arrow_schema, parquet_schema, overture_type, column)?;
                leaves.push(resolved.leaf);
                let typed = compile_in_list(column, &resolved.kind, values)?;
                Ok(CompiledNode::InList {
                    path: resolved.path,
                    leaf: resolved.leaf,
                    list: typed,
                })
            }
            Self::IsNull { column, negated } => {
                let resolved =
                    resolve_any_column(arrow_schema, parquet_schema, overture_type, column)?;
                leaves.extend(resolved.leaf_span);
                Ok(CompiledNode::IsNull {
                    path: resolved.path,
                    scalar_leaf: resolved.scalar_leaf,
                    negated: *negated,
                })
            }
            Self::And(a, b) => Ok(CompiledNode::And(
                Box::new(a.compile(arrow_schema, parquet_schema, overture_type, leaves)?),
                Box::new(b.compile(arrow_schema, parquet_schema, overture_type, leaves)?),
            )),
            Self::Or(a, b) => Ok(CompiledNode::Or(
                Box::new(a.compile(arrow_schema, parquet_schema, overture_type, leaves)?),
                Box::new(b.compile(arrow_schema, parquet_schema, overture_type, leaves)?),
            )),
            Self::Not(inner) => Ok(CompiledNode::Not(Box::new(inner.compile(
                arrow_schema,
                parquet_schema,
                overture_type,
                leaves,
            )?))),
        }
    }
}

/// Custom Arrow batch predicate registered via [`Query::filter_fn`](crate::Query::filter_fn).
#[derive(Clone)]
pub(crate) struct CustomFilter {
    columns: Arc<[String]>,
    #[allow(clippy::type_complexity)]
    predicate: Arc<dyn Fn(&RecordBatch) -> Result<BooleanArray, ArrowError> + Send + Sync>,
}

impl fmt::Debug for CustomFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomFilter")
            .field("columns", &self.columns)
            .finish_non_exhaustive()
    }
}

impl CustomFilter {
    pub(crate) fn new<I, S, F>(columns: I, predicate: F) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
        F: Fn(&RecordBatch) -> Result<BooleanArray, ArrowError> + Send + Sync + 'static,
    {
        let cols: Vec<String> = columns
            .into_iter()
            .map(|c| c.as_ref().to_string())
            .collect();
        Self {
            columns: cols.into(),
            predicate: Arc::new(predicate),
        }
    }

    pub(crate) fn validate_non_empty(&self) -> Result<()> {
        if self.columns.is_empty() {
            return Err(Error::EmptyColumns);
        }
        Ok(())
    }

    pub(crate) fn compile(
        &self,
        arrow_schema: &Schema,
        parquet_schema: &SchemaDescriptor,
        overture_type: OvertureType,
    ) -> Result<Box<dyn ArrowPredicate>> {
        let mask = projection_mask(arrow_schema, parquet_schema, overture_type, &self.columns)?;
        let f = Arc::clone(&self.predicate);
        Ok(Box::new(ArrowPredicateFn::new(mask, move |batch| {
            let out = f(&batch)?;
            if out.len() != batch.num_rows() {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "filter_fn returned {} rows for batch of {} rows",
                    out.len(),
                    batch.num_rows()
                )));
            }
            Ok(drop_nulls(out))
        })))
    }
}

#[derive(Debug, Clone, Copy)]
enum IntKind {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
}

impl IntKind {
    fn is_unsigned(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }
}

#[derive(Debug, Clone, Copy)]
enum ScalarKind {
    Bool,
    Int(IntKind),
    Float,
    Utf8,
}

struct ResolvedScalar {
    path: Arc<[String]>,
    leaf: usize,
    kind: ScalarKind,
}

fn scalar_kind(dt: &DataType) -> Option<ScalarKind> {
    match dt {
        DataType::Boolean => Some(ScalarKind::Bool),
        DataType::Int8 => Some(ScalarKind::Int(IntKind::I8)),
        DataType::Int16 => Some(ScalarKind::Int(IntKind::I16)),
        DataType::Int32 => Some(ScalarKind::Int(IntKind::I32)),
        DataType::Int64 => Some(ScalarKind::Int(IntKind::I64)),
        DataType::UInt8 => Some(ScalarKind::Int(IntKind::U8)),
        DataType::UInt16 => Some(ScalarKind::Int(IntKind::U16)),
        DataType::UInt32 => Some(ScalarKind::Int(IntKind::U32)),
        DataType::UInt64 => Some(ScalarKind::Int(IntKind::U64)),
        DataType::Float32 | DataType::Float64 => Some(ScalarKind::Float),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Some(ScalarKind::Utf8),
        DataType::Dictionary(_, value_type) => scalar_kind(value_type),
        _ => None,
    }
}

fn walk_schema_path<'a>(
    arrow_schema: &'a Schema,
    overture_type: OvertureType,
    column: &str,
) -> Result<(Vec<&'a str>, &'a Field)> {
    let parts: Vec<&str> = column.split('.').collect();
    if parts.iter().any(|p| p.is_empty()) {
        return Err(Error::UnknownColumn {
            overture_type,
            column: column.to_string(),
        });
    }
    let first_name = parts[0];
    let mut field = arrow_schema
        .field_with_name(first_name)
        .map_err(|_| Error::UnknownColumn {
            overture_type,
            column: column.to_string(),
        })?;
    let mut canonical = Vec::with_capacity(parts.len());
    canonical.push(field.name().as_str());
    for seg in &parts[1..] {
        match field.data_type() {
            DataType::Struct(fields) => {
                field = fields
                    .iter()
                    .find(|f| f.name() == seg)
                    .map(AsRef::as_ref)
                    .ok_or_else(|| Error::UnknownColumn {
                        overture_type,
                        column: column.to_string(),
                    })?;
                canonical.push(field.name().as_str());
            }
            other => {
                return Err(Error::InvalidFilter(format!(
                    "cannot traverse non-struct field {:?} ({other}) in column {column:?}",
                    field.name()
                )));
            }
        }
    }
    Ok((canonical, field))
}

fn resolve_scalar_column(
    arrow_schema: &Schema,
    parquet_schema: &SchemaDescriptor,
    overture_type: OvertureType,
    column: &str,
) -> Result<ResolvedScalar> {
    let (parts, field) = walk_schema_path(arrow_schema, overture_type, column)?;
    let kind = scalar_kind(field.data_type()).ok_or_else(|| {
        Error::InvalidFilter(format!(
            "column {column:?} has unsupported filter type {}; use filter_fn for complex or binary columns",
            field.data_type()
        ))
    })?;
    let leaf = leaf_index(parquet_schema, &parts).ok_or_else(|| Error::UnknownColumn {
        overture_type,
        column: column.to_string(),
    })?;
    let path: Vec<String> = parts.into_iter().map(str::to_owned).collect();
    Ok(ResolvedScalar {
        path: path.into(),
        leaf,
        kind,
    })
}

/// Resolve any column path for `is_null` / `is_not_null`, returning
/// `(path, leaf_range_for_projection, exact_scalar_leaf_for_stats)`.
struct ResolvedAnyColumn {
    path: Arc<[String]>,
    leaf_span: std::ops::Range<usize>,
    scalar_leaf: Option<usize>,
}

fn resolve_any_column(
    arrow_schema: &Schema,
    parquet_schema: &SchemaDescriptor,
    overture_type: OvertureType,
    column: &str,
) -> Result<ResolvedAnyColumn> {
    let (parts, field) = walk_schema_path(arrow_schema, overture_type, column)?;
    let leaf_span = leaf_range(arrow_schema, column).ok_or_else(|| Error::UnknownColumn {
        overture_type,
        column: column.to_string(),
    })?;
    let scalar_leaf = if scalar_kind(field.data_type()).is_some() {
        leaf_index(parquet_schema, &parts)
    } else {
        None
    };
    let path: Vec<String> = parts.into_iter().map(str::to_owned).collect();
    Ok(ResolvedAnyColumn {
        path: path.into(),
        leaf_span,
        scalar_leaf,
    })
}

#[derive(Debug, Clone)]
enum TypedScalar {
    Bool(bool),
    Int { kind: IntKind, value: i128 },
    Float(f64),
    Utf8(String),
}

fn scalar_to_i128(value: &Scalar) -> Option<i128> {
    match value {
        Scalar::Int64(v) => Some(i128::from(*v)),
        Scalar::UInt64(v) => Some(i128::from(*v)),
        _ => None,
    }
}

fn scalar_to_f64(value: &Scalar) -> Option<f64> {
    match value {
        Scalar::Float64(v) => Some(*v),
        Scalar::Int64(v) => Some(*v as f64),
        Scalar::UInt64(v) => Some(*v as f64),
        _ => None,
    }
}

fn coerce_scalar(column: &str, kind: &ScalarKind, value: &Scalar) -> Result<TypedScalar> {
    match (kind, value) {
        (ScalarKind::Bool, Scalar::Bool(v)) => Ok(TypedScalar::Bool(*v)),
        (ScalarKind::Int(int_kind), _) => {
            let Some(v) = scalar_to_i128(value) else {
                return Err(type_mismatch(column, "an integer", value));
            };
            Ok(TypedScalar::Int {
                kind: *int_kind,
                value: v,
            })
        }
        (ScalarKind::Float, _) => {
            let Some(v) = scalar_to_f64(value) else {
                return Err(type_mismatch(column, "a number", value));
            };
            Ok(TypedScalar::Float(v))
        }
        (ScalarKind::Utf8, Scalar::String(s)) => Ok(TypedScalar::Utf8(s.clone())),
        (ScalarKind::Bool, _) => Err(type_mismatch(column, "a bool", value)),
        (ScalarKind::Utf8, _) => Err(type_mismatch(column, "a string", value)),
    }
}

fn type_mismatch(column: &str, expected: &str, got: &Scalar) -> Error {
    Error::InvalidFilter(format!(
        "column {column:?} expects {expected}, got {}",
        got.type_name()
    ))
}

#[derive(Debug, Clone)]
enum TypedList {
    Empty,
    Bool {
        has_true: bool,
        has_false: bool,
    },
    Int {
        kind: IntKind,
        sorted: Arc<[i128]>,
        set: Arc<HashSet<i128>>,
    },
    Float {
        values: Arc<[f64]>,
    },
    Utf8 {
        sorted: Arc<[String]>,
        set: Arc<HashSet<String>>,
    },
}

fn compile_in_list(column: &str, kind: &ScalarKind, values: &[Scalar]) -> Result<TypedList> {
    if values.is_empty() {
        return Ok(TypedList::Empty);
    }
    match kind {
        ScalarKind::Bool => {
            let mut has_true = false;
            let mut has_false = false;
            for v in values {
                match v {
                    Scalar::Bool(true) => has_true = true,
                    Scalar::Bool(false) => has_false = true,
                    other => return Err(type_mismatch(column, "a bool", other)),
                }
            }
            Ok(TypedList::Bool {
                has_true,
                has_false,
            })
        }
        ScalarKind::Int(int_kind) => {
            let mut sorted = Vec::with_capacity(values.len());
            let mut set = HashSet::with_capacity(values.len());
            for v in values {
                let Some(n) = scalar_to_i128(v) else {
                    return Err(type_mismatch(column, "an integer", v));
                };
                if set.insert(n) {
                    sorted.push(n);
                }
            }
            sorted.sort_unstable();
            Ok(TypedList::Int {
                kind: *int_kind,
                sorted: sorted.into(),
                set: Arc::new(set),
            })
        }
        ScalarKind::Float => {
            let mut nums = Vec::with_capacity(values.len());
            for v in values {
                let Some(n) = scalar_to_f64(v) else {
                    return Err(type_mismatch(column, "a number", v));
                };
                if !nums.contains(&n) {
                    nums.push(n);
                }
            }
            nums.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
            Ok(TypedList::Float {
                values: nums.into(),
            })
        }
        ScalarKind::Utf8 => {
            let mut sorted = Vec::with_capacity(values.len());
            let mut set = HashSet::with_capacity(values.len());
            for v in values {
                let Scalar::String(s) = v else {
                    return Err(type_mismatch(column, "a string", v));
                };
                if set.insert(s.clone()) {
                    sorted.push(s.clone());
                }
            }
            sorted.sort_unstable();
            Ok(TypedList::Utf8 {
                sorted: sorted.into(),
                set: Arc::new(set),
            })
        }
    }
}

#[derive(Debug)]
enum CompiledNode {
    Cmp {
        path: Arc<[String]>,
        leaf: usize,
        op: CmpOp,
        value: TypedScalar,
    },
    InList {
        path: Arc<[String]>,
        leaf: usize,
        list: TypedList,
    },
    IsNull {
        path: Arc<[String]>,
        scalar_leaf: Option<usize>,
        negated: bool,
    },
    And(Box<CompiledNode>, Box<CompiledNode>),
    Or(Box<CompiledNode>, Box<CompiledNode>),
    Not(Box<CompiledNode>),
}

/// Over-approximation of truth values a filter expression may take in a row group.
#[derive(Debug, Clone, Copy)]
struct RgEval {
    can_be_true: bool,
    can_be_false: bool,
}

impl RgEval {
    const BOTH: Self = Self {
        can_be_true: true,
        can_be_false: true,
    };
    const NEITHER: Self = Self {
        can_be_true: false,
        can_be_false: false,
    };

    fn invert(self) -> Self {
        Self {
            can_be_true: self.can_be_false,
            can_be_false: self.can_be_true,
        }
    }
}

fn rg_all_null(rg: &RowGroupMetaData, leaf: usize) -> bool {
    let num_rows = rg.num_rows();
    if num_rows <= 0 {
        return true;
    }
    rg.column(leaf)
        .statistics()
        .and_then(Statistics::null_count_opt)
        .is_some_and(|nulls| nulls >= num_rows as u64)
}

fn eval_ord_stats<T: Ord + ?Sized>(
    op: CmpOp,
    val: &T,
    min: Option<&T>,
    max: Option<&T>,
    exact: bool,
) -> RgEval {
    let eq_eval = RgEval {
        can_be_true: !min.is_some_and(|lo| lo > val) && !max.is_some_and(|hi| hi < val),
        can_be_false: !(exact
            && min.is_some_and(|lo| lo == val)
            && max.is_some_and(|hi| hi == val)),
    };
    let lt_eval = RgEval {
        can_be_true: !min.is_some_and(|lo| lo >= val),
        can_be_false: !max.is_some_and(|hi| hi < val),
    };
    let lte_eval = RgEval {
        can_be_true: !min.is_some_and(|lo| lo > val),
        can_be_false: !max.is_some_and(|hi| hi <= val),
    };
    match op {
        CmpOp::Eq => eq_eval,
        CmpOp::Ne => eq_eval.invert(),
        CmpOp::Lt => lt_eval,
        CmpOp::Gte => lt_eval.invert(),
        CmpOp::Lte => lte_eval,
        CmpOp::Gt => lte_eval.invert(),
    }
}

fn eval_f64_stats(op: CmpOp, val: f64, min: Option<f64>, max: Option<f64>) -> RgEval {
    if min.is_some_and(f64::is_nan) || max.is_some_and(f64::is_nan) {
        return RgEval::BOTH;
    }
    // Parquet omits NaNs from finite min/max bounds when finite values are
    // present, so a hidden NaN can always make IEEE 754 `==`, `<`, `<=`, `>`,
    // and `>=` evaluate to false (and `!=` evaluate to true).
    let in_range = !min.is_some_and(|lo| lo > val) && !max.is_some_and(|hi| hi < val);
    match op {
        CmpOp::Eq => RgEval {
            can_be_true: in_range,
            can_be_false: true,
        },
        CmpOp::Ne => RgEval {
            can_be_true: true,
            can_be_false: in_range,
        },
        CmpOp::Lt => RgEval {
            can_be_true: !min.is_some_and(|lo| lo >= val),
            can_be_false: true,
        },
        CmpOp::Lte => RgEval {
            can_be_true: !min.is_some_and(|lo| lo > val),
            can_be_false: true,
        },
        CmpOp::Gt => RgEval {
            can_be_true: !max.is_some_and(|hi| hi <= val),
            can_be_false: true,
        },
        CmpOp::Gte => RgEval {
            can_be_true: !max.is_some_and(|hi| hi < val),
            can_be_false: true,
        },
    }
}

fn int_stats(stats: Option<&Statistics>, kind: IntKind) -> (Option<i128>, Option<i128>, bool) {
    match stats {
        Some(Statistics::Int32(s)) => {
            let exact = s.min_is_exact() && s.max_is_exact();
            if kind.is_unsigned() {
                (
                    s.min_opt().map(|v| i128::from(*v as u32)),
                    s.max_opt().map(|v| i128::from(*v as u32)),
                    exact,
                )
            } else {
                (
                    s.min_opt().map(|v| i128::from(*v)),
                    s.max_opt().map(|v| i128::from(*v)),
                    exact,
                )
            }
        }
        Some(Statistics::Int64(s)) => {
            let exact = s.min_is_exact() && s.max_is_exact();
            if kind.is_unsigned() {
                (
                    s.min_opt().map(|v| i128::from(*v as u64)),
                    s.max_opt().map(|v| i128::from(*v as u64)),
                    exact,
                )
            } else {
                (
                    s.min_opt().map(|v| i128::from(*v)),
                    s.max_opt().map(|v| i128::from(*v)),
                    exact,
                )
            }
        }
        _ => (None, None, false),
    }
}

fn float_stats(stats: Option<&Statistics>) -> (Option<f64>, Option<f64>) {
    match stats {
        Some(Statistics::Double(s)) => (s.min_opt().copied(), s.max_opt().copied()),
        Some(Statistics::Float(s)) => (
            s.min_opt().map(|v| f64::from(*v)),
            s.max_opt().map(|v| f64::from(*v)),
        ),
        _ => (None, None),
    }
}

fn bytes_stats(stats: Option<&Statistics>) -> (Option<&[u8]>, Option<&[u8]>, bool) {
    match stats {
        Some(Statistics::ByteArray(s)) => (
            s.min_bytes_opt(),
            s.max_bytes_opt(),
            s.min_is_exact() && s.max_is_exact(),
        ),
        Some(Statistics::FixedLenByteArray(s)) => (
            s.min_bytes_opt(),
            s.max_bytes_opt(),
            s.min_is_exact() && s.max_is_exact(),
        ),
        _ => (None, None, false),
    }
}

fn any_i128_in_range(sorted: &[i128], min: Option<i128>, max: Option<i128>) -> bool {
    let start = match min {
        Some(lo) => sorted.partition_point(|v| *v < lo),
        None => 0,
    };
    let Some(candidate) = sorted.get(start) else {
        return false;
    };
    max.is_none_or(|hi| *candidate <= hi)
}

fn any_f64_in_range(sorted: &[f64], min: Option<f64>, max: Option<f64>) -> bool {
    if min.is_some_and(f64::is_nan) || max.is_some_and(f64::is_nan) {
        return !sorted.is_empty();
    }
    let start = match min {
        Some(lo) => sorted.partition_point(|v| *v < lo),
        None => 0,
    };
    let Some(candidate) = sorted.get(start) else {
        return false;
    };
    max.is_none_or(|hi| *candidate <= hi)
}

fn any_str_in_range(sorted: &[String], min: Option<&[u8]>, max: Option<&[u8]>) -> bool {
    let start = match min {
        Some(lo) => sorted.partition_point(|v| v.as_bytes() < lo),
        None => 0,
    };
    let Some(candidate) = sorted.get(start) else {
        return false;
    };
    max.is_none_or(|hi| candidate.as_bytes() <= hi)
}

impl CompiledNode {
    fn eval_rg(&self, rg: &RowGroupMetaData) -> RgEval {
        if rg.num_rows() <= 0 {
            return RgEval::NEITHER;
        }
        match self {
            Self::Cmp {
                leaf, op, value, ..
            } => {
                if rg_all_null(rg, *leaf) {
                    return RgEval::NEITHER;
                }
                let stats = rg.column(*leaf).statistics();
                match value {
                    TypedScalar::Bool(v) => match stats {
                        Some(Statistics::Boolean(s)) => eval_ord_stats(
                            *op,
                            v,
                            s.min_opt(),
                            s.max_opt(),
                            s.min_is_exact() && s.max_is_exact(),
                        ),
                        _ => RgEval::BOTH,
                    },
                    TypedScalar::Int { kind, value } => {
                        let (min, max, exact) = int_stats(stats, *kind);
                        eval_ord_stats(*op, value, min.as_ref(), max.as_ref(), exact)
                    }
                    TypedScalar::Float(v) => {
                        let (min, max) = float_stats(stats);
                        eval_f64_stats(*op, *v, min, max)
                    }
                    TypedScalar::Utf8(s) => {
                        let (min, max, exact) = bytes_stats(stats);
                        eval_ord_stats(*op, s.as_bytes(), min, max, exact)
                    }
                }
            }
            Self::InList { leaf, list, .. } => {
                if matches!(list, TypedList::Empty) {
                    return RgEval {
                        can_be_true: false,
                        can_be_false: true,
                    };
                }
                if rg_all_null(rg, *leaf) {
                    return RgEval::NEITHER;
                }
                let stats = rg.column(*leaf).statistics();
                match list {
                    TypedList::Empty => unreachable!(),
                    TypedList::Bool {
                        has_true,
                        has_false,
                    } => match stats {
                        Some(Statistics::Boolean(s)) => {
                            let min = s.min_opt().copied();
                            let max = s.max_opt().copied();
                            let exact = s.min_is_exact() && s.max_is_exact();
                            let can_have_true = max != Some(false);
                            let can_have_false = min != Some(true);
                            RgEval {
                                can_be_true: (*has_true && can_have_true)
                                    || (*has_false && can_have_false),
                                can_be_false: (!*has_true && (can_have_true || !exact))
                                    || (!*has_false && (can_have_false || !exact)),
                            }
                        }
                        _ => RgEval::BOTH,
                    },
                    TypedList::Int { kind, sorted, set } => {
                        let (min, max, exact) = int_stats(stats, *kind);
                        let only_one_in_set =
                            exact && min.is_some() && min == max && set.contains(&min.unwrap());
                        RgEval {
                            can_be_true: any_i128_in_range(sorted, min, max),
                            can_be_false: !only_one_in_set,
                        }
                    }
                    TypedList::Float { values } => {
                        let (min, max) = float_stats(stats);
                        RgEval {
                            can_be_true: any_f64_in_range(values, min, max),
                            // Parquet omits NaNs from finite min/max, so a hidden NaN
                            // could still fail membership under `!in_list(...)`.
                            can_be_false: true,
                        }
                    }
                    TypedList::Utf8 { sorted, set } => {
                        let (min, max, exact) = bytes_stats(stats);
                        let only_one_in_set = exact
                            && min.is_some()
                            && min == max
                            && std::str::from_utf8(min.unwrap())
                                .ok()
                                .is_some_and(|s| set.contains(s));
                        RgEval {
                            can_be_true: any_str_in_range(sorted, min, max),
                            can_be_false: !only_one_in_set,
                        }
                    }
                }
            }
            Self::IsNull {
                scalar_leaf,
                negated,
                ..
            } => {
                let Some(leaf) = scalar_leaf else {
                    return RgEval::BOTH;
                };
                let num_rows = rg.num_rows() as u64;
                let nulls = rg
                    .column(*leaf)
                    .statistics()
                    .and_then(Statistics::null_count_opt);
                let is_null_eval = RgEval {
                    can_be_true: nulls != Some(0),
                    can_be_false: nulls.is_none_or(|n| n < num_rows),
                };
                if *negated {
                    is_null_eval.invert()
                } else {
                    is_null_eval
                }
            }
            Self::And(a, b) => {
                let l = a.eval_rg(rg);
                let r = b.eval_rg(rg);
                RgEval {
                    can_be_true: l.can_be_true && r.can_be_true,
                    can_be_false: l.can_be_false || r.can_be_false,
                }
            }
            Self::Or(a, b) => {
                let l = a.eval_rg(rg);
                let r = b.eval_rg(rg);
                RgEval {
                    can_be_true: l.can_be_true || r.can_be_true,
                    can_be_false: l.can_be_false && r.can_be_false,
                }
            }
            Self::Not(inner) => inner.eval_rg(rg).invert(),
        }
    }

    fn eval_batch(&self, batch: &RecordBatch) -> Result<BooleanArray, ArrowError> {
        match self {
            Self::Cmp {
                path, op, value, ..
            } => {
                let (col, parent_nulls) = extract_column(batch, path)?;
                let mask = eval_cmp(&col, *op, value)?;
                Ok(with_parent_nulls(mask, parent_nulls))
            }
            Self::InList { path, list, .. } => {
                if matches!(list, TypedList::Empty) {
                    return Ok(BooleanArray::new(
                        BooleanBuffer::new_unset(batch.num_rows()),
                        None,
                    ));
                }
                let (col, parent_nulls) = extract_column(batch, path)?;
                let mask = eval_in_list(&col, list)?;
                Ok(with_parent_nulls(mask, parent_nulls))
            }
            Self::IsNull { path, negated, .. } => {
                let (col, parent_nulls) = extract_column(batch, path)?;
                let leaf_nulls = col.logical_nulls();
                let effective = NullBuffer::union(parent_nulls.as_ref(), leaf_nulls.as_ref());
                let len = batch.num_rows();
                let values = match effective {
                    Some(nulls) => {
                        if *negated {
                            nulls.into_inner()
                        } else {
                            !&nulls.into_inner()
                        }
                    }
                    None => {
                        if *negated {
                            BooleanBuffer::new_set(len)
                        } else {
                            BooleanBuffer::new_unset(len)
                        }
                    }
                };
                Ok(BooleanArray::new(values, None))
            }
            Self::And(a, b) => and_kleene(&a.eval_batch(batch)?, &b.eval_batch(batch)?),
            Self::Or(a, b) => or_kleene(&a.eval_batch(batch)?, &b.eval_batch(batch)?),
            Self::Not(inner) => not(&inner.eval_batch(batch)?),
        }
    }
}

fn extract_column(
    batch: &RecordBatch,
    path: &[String],
) -> Result<(ArrayRef, Option<NullBuffer>), ArrowError> {
    let mut arr = batch
        .column_by_name(&path[0])
        .ok_or_else(|| ArrowError::SchemaError(format!("missing column {:?}", path[0])))?
        .clone();
    let mut parent_nulls: Option<NullBuffer> = None;
    for seg in &path[1..] {
        let s = arr.as_struct_opt().ok_or_else(|| {
            ArrowError::SchemaError(format!("expected struct while resolving {seg:?}"))
        })?;
        parent_nulls = NullBuffer::union(parent_nulls.as_ref(), s.nulls());
        arr = s
            .column_by_name(seg)
            .ok_or_else(|| ArrowError::SchemaError(format!("missing struct field {seg:?}")))?
            .clone();
    }
    Ok((arr, parent_nulls))
}

fn with_parent_nulls(mask: BooleanArray, parent_nulls: Option<NullBuffer>) -> BooleanArray {
    if parent_nulls.is_none() {
        return mask;
    }
    let nulls = NullBuffer::union(parent_nulls.as_ref(), mask.nulls());
    let (values, _) = mask.into_parts();
    BooleanArray::new(values, nulls)
}

fn const_with_nulls(len: usize, value: bool, nulls: Option<NullBuffer>) -> BooleanArray {
    let values = if value {
        BooleanBuffer::new_set(len)
    } else {
        BooleanBuffer::new_unset(len)
    };
    BooleanArray::new(values, nulls)
}

fn apply_cmp_datum(
    col: &dyn arrow::array::Datum,
    rhs: &dyn arrow::array::Datum,
    op: CmpOp,
) -> Result<BooleanArray, ArrowError> {
    match op {
        CmpOp::Eq => eq(col, rhs),
        CmpOp::Ne => neq(col, rhs),
        CmpOp::Lt => lt(col, rhs),
        CmpOp::Lte => lt_eq(col, rhs),
        CmpOp::Gt => gt(col, rhs),
        CmpOp::Gte => gt_eq(col, rhs),
    }
}

fn cmp_int_array<T>(col: &ArrayRef, op: CmpOp, target: i128) -> Result<BooleanArray, ArrowError>
where
    T: ArrowPrimitiveType,
    T::Native: TryFrom<i128>,
{
    let arr = col.as_primitive_opt::<T>().ok_or_else(|| {
        ArrowError::SchemaError(format!(
            "expected {:?}, got {}",
            T::DATA_TYPE,
            col.data_type()
        ))
    })?;
    if let Ok(native) = T::Native::try_from(target) {
        return apply_cmp_datum(arr, &PrimitiveArray::<T>::new_scalar(native), op);
    }
    let val = if target < 0 {
        // Every value in `arr` is strictly greater than `target`.
        matches!(op, CmpOp::Ne | CmpOp::Gt | CmpOp::Gte)
    } else {
        // Every value in `arr` is strictly less than `target`.
        matches!(op, CmpOp::Ne | CmpOp::Lt | CmpOp::Lte)
    };
    Ok(const_with_nulls(arr.len(), val, arr.logical_nulls()))
}

fn unwrap_dictionary(col: &ArrayRef) -> Result<Cow<'_, ArrayRef>, ArrowError> {
    match col.data_type() {
        DataType::Dictionary(_, value_type) => Ok(Cow::Owned(cast(col, value_type)?)),
        _ => Ok(Cow::Borrowed(col)),
    }
}

fn eval_cmp(col: &ArrayRef, op: CmpOp, value: &TypedScalar) -> Result<BooleanArray, ArrowError> {
    let col = unwrap_dictionary(col)?;
    let col = col.as_ref();
    match value {
        TypedScalar::Bool(v) => {
            let arr = col.as_boolean_opt().ok_or_else(|| {
                ArrowError::SchemaError(format!("expected Boolean, got {}", col.data_type()))
            })?;
            apply_cmp_datum(arr, &BooleanArray::new_scalar(*v), op)
        }
        TypedScalar::Int { kind, value } => match kind {
            IntKind::I8 => cmp_int_array::<Int8Type>(col, op, *value),
            IntKind::I16 => cmp_int_array::<Int16Type>(col, op, *value),
            IntKind::I32 => cmp_int_array::<Int32Type>(col, op, *value),
            IntKind::I64 => cmp_int_array::<Int64Type>(col, op, *value),
            IntKind::U8 => cmp_int_array::<UInt8Type>(col, op, *value),
            IntKind::U16 => cmp_int_array::<UInt16Type>(col, op, *value),
            IntKind::U32 => cmp_int_array::<UInt32Type>(col, op, *value),
            IntKind::U64 => cmp_int_array::<UInt64Type>(col, op, *value),
        },
        TypedScalar::Float(target) => {
            let casted = if *col.data_type() == DataType::Float64 {
                Cow::Borrowed(col)
            } else {
                Cow::Owned(cast(col, &DataType::Float64)?)
            };
            let arr = casted
                .as_primitive_opt::<arrow::datatypes::Float64Type>()
                .ok_or_else(|| {
                    ArrowError::SchemaError(format!("expected Float64, got {}", casted.data_type()))
                })?;
            let nulls = arr.logical_nulls();
            let target = *target;
            // Use IEEE 754 comparisons rather than Arrow's `totalOrder` kernel so
            // `-0.0 == +0.0` matches `in_list` and NaN never satisfies `<`/`>`/`<=`/`>=`.
            let values = BooleanBuffer::collect_bool(arr.len(), |i| {
                if !arr.is_valid(i) {
                    return false;
                }
                let v = arr.value(i);
                match op {
                    CmpOp::Eq => v == target,
                    CmpOp::Ne => v != target,
                    CmpOp::Lt => v < target,
                    CmpOp::Lte => v <= target,
                    CmpOp::Gt => v > target,
                    CmpOp::Gte => v >= target,
                }
            });
            Ok(BooleanArray::new(values, nulls))
        }
        TypedScalar::Utf8(s) => match col.data_type() {
            DataType::Utf8 => {
                apply_cmp_datum(&col.as_string::<i32>(), &StringArray::new_scalar(s), op)
            }
            DataType::LargeUtf8 => apply_cmp_datum(
                &col.as_string::<i64>(),
                &LargeStringArray::new_scalar(s),
                op,
            ),
            DataType::Utf8View => {
                apply_cmp_datum(&col.as_string_view(), &StringViewArray::new_scalar(s), op)
            }
            other => Err(ArrowError::SchemaError(format!(
                "expected Utf8/LargeUtf8/Utf8View, got {other}"
            ))),
        },
    }
}

fn in_list_int_array<T>(col: &ArrayRef, set: &HashSet<i128>) -> Result<BooleanArray, ArrowError>
where
    T: ArrowPrimitiveType,
    i128: From<T::Native>,
{
    let arr = col.as_primitive_opt::<T>().ok_or_else(|| {
        ArrowError::SchemaError(format!(
            "expected {:?}, got {}",
            T::DATA_TYPE,
            col.data_type()
        ))
    })?;
    let nulls = arr.logical_nulls();
    let values = BooleanBuffer::collect_bool(arr.len(), |i| {
        arr.is_valid(i) && set.contains(&i128::from(arr.value(i)))
    });
    Ok(BooleanArray::new(values, nulls))
}

fn eval_in_list(col: &ArrayRef, list: &TypedList) -> Result<BooleanArray, ArrowError> {
    let col = unwrap_dictionary(col)?;
    let col = col.as_ref();
    match list {
        TypedList::Empty => Ok(BooleanArray::new(BooleanBuffer::new_unset(col.len()), None)),
        TypedList::Bool {
            has_true,
            has_false,
        } => {
            let arr = col.as_boolean_opt().ok_or_else(|| {
                ArrowError::SchemaError(format!("expected Boolean, got {}", col.data_type()))
            })?;
            let nulls = arr.logical_nulls();
            let values = BooleanBuffer::collect_bool(arr.len(), |i| {
                arr.is_valid(i) && if arr.value(i) { *has_true } else { *has_false }
            });
            Ok(BooleanArray::new(values, nulls))
        }
        TypedList::Int { kind, set, .. } => match kind {
            IntKind::I8 => in_list_int_array::<Int8Type>(col, set),
            IntKind::I16 => in_list_int_array::<Int16Type>(col, set),
            IntKind::I32 => in_list_int_array::<Int32Type>(col, set),
            IntKind::I64 => in_list_int_array::<Int64Type>(col, set),
            IntKind::U8 => in_list_int_array::<UInt8Type>(col, set),
            IntKind::U16 => in_list_int_array::<UInt16Type>(col, set),
            IntKind::U32 => in_list_int_array::<UInt32Type>(col, set),
            IntKind::U64 => in_list_int_array::<UInt64Type>(col, set),
        },
        TypedList::Float { values: targets } => {
            let casted = if *col.data_type() == DataType::Float64 {
                Cow::Borrowed(col)
            } else {
                Cow::Owned(cast(col, &DataType::Float64)?)
            };
            let arr = casted
                .as_primitive_opt::<arrow::datatypes::Float64Type>()
                .ok_or_else(|| {
                    ArrowError::SchemaError(format!("expected Float64, got {}", casted.data_type()))
                })?;
            let nulls = arr.logical_nulls();
            let values = BooleanBuffer::collect_bool(arr.len(), |i| {
                if !arr.is_valid(i) {
                    return false;
                }
                let v = arr.value(i);
                targets.contains(&v)
            });
            Ok(BooleanArray::new(values, nulls))
        }
        TypedList::Utf8 { set, .. } => {
            let nulls = col.logical_nulls();
            let values = match col.data_type() {
                DataType::Utf8 => {
                    let arr = col.as_string::<i32>();
                    BooleanBuffer::collect_bool(arr.len(), |i| {
                        arr.is_valid(i) && set.contains(arr.value(i))
                    })
                }
                DataType::LargeUtf8 => {
                    let arr = col.as_string::<i64>();
                    BooleanBuffer::collect_bool(arr.len(), |i| {
                        arr.is_valid(i) && set.contains(arr.value(i))
                    })
                }
                DataType::Utf8View => {
                    let arr = col.as_string_view();
                    BooleanBuffer::collect_bool(arr.len(), |i| {
                        arr.is_valid(i) && set.contains(arr.value(i))
                    })
                }
                other => {
                    return Err(ArrowError::SchemaError(format!(
                        "expected Utf8/LargeUtf8/Utf8View, got {other}"
                    )));
                }
            };
            Ok(BooleanArray::new(values, nulls))
        }
    }
}

/// A [`Filter`] compiled against a specific Parquet file schema.
#[derive(Debug, Clone)]
pub(crate) struct CompiledFilter {
    root: Arc<CompiledNode>,
    leaves: Vec<usize>,
}

impl CompiledFilter {
    pub(crate) fn matches_row_group(&self, rg: &RowGroupMetaData) -> bool {
        self.root.eval_rg(rg).can_be_true
    }

    pub(crate) fn into_predicate(self, schema: &SchemaDescriptor) -> Box<dyn ArrowPredicate> {
        let mask = ProjectionMask::leaves(schema, self.leaves);
        let root = self.root;
        Box::new(ArrowPredicateFn::new(mask, move |batch| {
            Ok(drop_nulls(root.eval_batch(&batch)?))
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        BinaryArray, DictionaryArray, Float32Array, Int32Array, ListBuilder, StringBuilder,
        StructArray, UInt32Array,
    };
    use arrow::datatypes::Fields;
    use bytes::Bytes;
    use parquet::arrow::ArrowWriter;
    use parquet::arrow::arrow_reader::ArrowReaderMetadata;
    use parquet::file::properties::{EnabledStatistics, WriterProperties};

    fn metadata_for(batches: &[RecordBatch]) -> ArrowReaderMetadata {
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(2))
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .build();
        let mut buf = Vec::new();
        let mut w = ArrowWriter::try_new(&mut buf, batches[0].schema(), Some(props)).unwrap();
        for b in batches {
            w.write(b).unwrap();
        }
        w.close().unwrap();
        ArrowReaderMetadata::load(&Bytes::from(buf), Default::default()).unwrap()
    }

    fn eval_rows(meta: &ArrowReaderMetadata, batch: &RecordBatch, f: Filter) -> Vec<bool> {
        let compiled = f
            .compile(meta.schema(), meta.parquet_schema(), OvertureType::Building)
            .unwrap();
        let mut pred = compiled.into_predicate(meta.parquet_schema());
        pred.evaluate(batch.clone())
            .unwrap()
            .iter()
            .map(Option::unwrap)
            .collect()
    }

    fn sample_batch() -> RecordBatch {
        // 4 rows -> 2 row groups of 2 rows each when written with max_row_group_row_count(2):
        // RG 0: country=["US","US"], level=[2, 4], score=[0.2, 0.9], active=[true, false], u=[10, 20]
        // RG 1: country=[None, None], level=[None, 10], score=[None, 1.5], active=[None, true], u=[None, 3_000_000_000]
        let country: DictionaryArray<Int8Type> = vec![Some("US"), Some("US"), None, None]
            .into_iter()
            .collect();
        let level = Int32Array::from(vec![Some(2), Some(4), None, Some(10)]);
        let score = Float32Array::from(vec![Some(0.25), Some(0.75), None, Some(1.5)]);
        let active = BooleanArray::from(vec![Some(true), Some(false), None, Some(true)]);
        let u = UInt32Array::from(vec![Some(10), Some(20), None, Some(3_000_000_000)]);

        // Nested struct where row 2 has struct-level NULL even though child buffer has "Ghost".
        let primary = StringArray::from(vec![Some("Alpha"), None, Some("Ghost"), Some("Beta")]);
        let names_fields = Fields::from(vec![Field::new("primary", DataType::Utf8, true)]);
        let names = StructArray::new(
            names_fields,
            vec![Arc::new(primary) as ArrayRef],
            Some(NullBuffer::from(vec![true, true, false, true])),
        );

        let mut tags = ListBuilder::new(StringBuilder::new());
        tags.values().append_value("a");
        tags.append(true);
        tags.append(false);
        tags.append(false);
        tags.values().append_value("b");
        tags.append(true);
        let tags = tags.finish();

        let geom = BinaryArray::from(vec![Some(&b"wkb"[..]), Some(b"wkb"), None, Some(b"wkb")]);

        RecordBatch::try_from_iter([
            ("country", Arc::new(country) as ArrayRef),
            ("level", Arc::new(level) as ArrayRef),
            ("score", Arc::new(score) as ArrayRef),
            ("active", Arc::new(active) as ArrayRef),
            ("u", Arc::new(u) as ArrayRef),
            ("names", Arc::new(names) as ArrayRef),
            ("tags", Arc::new(tags) as ArrayRef),
            ("geometry", Arc::new(geom) as ArrayRef),
        ])
        .unwrap()
    }

    #[test]
    fn kleene_nulls_and_parent_struct_nulls_behave_like_sql() {
        let batch = sample_batch();
        let meta = metadata_for(std::slice::from_ref(&batch));

        // Row 2 has struct-level NULL on `names`, so `"Ghost"` in child buffer must be ignored.
        assert_eq!(
            eval_rows(&meta, &batch, col("names.primary").eq("Ghost")),
            vec![false, false, false, false]
        );
        assert_eq!(
            eval_rows(&meta, &batch, col("names.primary").ne("Alpha")),
            vec![false, false, false, true]
        );
        assert_eq!(
            eval_rows(&meta, &batch, !col("names.primary").eq("Alpha")),
            vec![false, false, false, true]
        );
        assert_eq!(
            eval_rows(&meta, &batch, col("names.primary").is_null()),
            vec![false, true, true, false]
        );
        assert_eq!(
            eval_rows(&meta, &batch, col("names.primary").is_not_null()),
            vec![true, false, false, true]
        );
        assert_eq!(
            eval_rows(&meta, &batch, col("names").is_null()),
            vec![false, false, true, false]
        );
        assert_eq!(
            eval_rows(&meta, &batch, col("tags").is_not_null()),
            vec![true, false, false, true]
        );

        // Kleene OR: row 2 has country=None, level=None; row 3 has country=None, level=10 -> true!
        assert_eq!(
            eval_rows(
                &meta,
                &batch,
                col("country").eq("CA").or(col("level").gte(10))
            ),
            vec![false, false, false, true]
        );

        // Kleene NOT IN: null rows do not match `!in_list(...)`, while `!in_list([])` is true everywhere.
        assert_eq!(
            eval_rows(&meta, &batch, !col("names.primary").in_list(["Alpha"])),
            vec![false, false, false, true]
        );
        assert_eq!(
            eval_rows(
                &meta,
                &batch,
                !col("names.primary").in_list(Vec::<&str>::new())
            ),
            vec![true, true, true, true]
        );
    }

    #[test]
    fn numeric_coercions_and_out_of_range_integer_bounds_are_exact() {
        let batch = sample_batch();
        let meta = metadata_for(std::slice::from_ref(&batch));

        // Integer scalar against Float32 column (`score`).
        assert_eq!(
            eval_rows(&meta, &batch, col("score").gt(1)),
            vec![false, false, false, true]
        );
        assert_eq!(
            eval_rows(&meta, &batch, col("score").in_list([0.25_f32, 1.5_f32])),
            vec![true, false, false, true]
        );

        // Unsigned UInt32 with value > i32::MAX (3_000_000_000) and negative Int64 bound.
        assert_eq!(
            eval_rows(&meta, &batch, col("u").gt(2_500_000_000_u32)),
            vec![false, false, false, true]
        );
        assert_eq!(
            eval_rows(&meta, &batch, col("u").gt(-5_i64)),
            vec![true, true, false, true]
        );
        assert_eq!(
            eval_rows(&meta, &batch, col("u").lt(-5_i64)),
            vec![false, false, false, false]
        );

        // Int32 compared against i64 > i32::MAX.
        assert_eq!(
            eval_rows(&meta, &batch, col("level").lt(10_000_000_000_i64)),
            vec![true, true, false, true]
        );
        assert_eq!(
            eval_rows(&meta, &batch, col("active").in_list([true])),
            vec![true, false, false, true]
        );
    }

    #[test]
    fn row_group_statistics_prune_comparisons_nulls_and_negations() {
        let batch = sample_batch();
        let meta = metadata_for(std::slice::from_ref(&batch));
        let rgs = meta.metadata().row_groups();
        assert_eq!(rgs.len(), 2);

        let kept = |f: Filter| -> Vec<usize> {
            let compiled = f
                .compile(meta.schema(), meta.parquet_schema(), OvertureType::Building)
                .unwrap();
            rgs.iter()
                .enumerate()
                .filter(|(_, rg)| compiled.matches_row_group(rg))
                .map(|(i, _)| i)
                .collect()
        };

        // RG 0 has country=["US","US"] (exact min=max="US"), RG 1 is all-null.
        assert_eq!(kept(col("country").eq("US")), vec![0]);
        assert_eq!(kept(col("country").eq("CA")), Vec::<usize>::new());
        // `!country.eq("US")` is false on RG 0 (all "US") AND unknown on RG 1 (all null)!
        assert_eq!(kept(!col("country").eq("US")), Vec::<usize>::new());
        assert_eq!(kept(col("country").ne("US")), Vec::<usize>::new());
        assert_eq!(kept(col("country").is_null()), vec![1]);
        assert_eq!(kept(col("country").is_not_null()), vec![0]);

        // Unsigned UInt32 high-bit stats (RG 0: 10..=20, RG 1: 3_000_000_000).
        assert_eq!(kept(col("u").gt(100_u32)), vec![1]);
        assert_eq!(kept(col("u").in_list([15_u32, 25_u32])), vec![0]);
        assert_eq!(
            kept(col("u").in_list([50_u32, 100_u32])),
            Vec::<usize>::new()
        );

        // Combinators.
        assert_eq!(kept(col("level").lte(4).and(col("score").lt(0.5))), vec![0]);
        assert_eq!(kept(col("level").eq(99).or(col("level").eq(10))), vec![1]);
    }

    #[test]
    fn rejects_invalid_columns_types_and_nan() {
        let batch = sample_batch();
        let meta = metadata_for(std::slice::from_ref(&batch));
        let check = |f: Filter| {
            f.validate()?;
            f.compile(meta.schema(), meta.parquet_schema(), OvertureType::Building)
                .map(|_| ())
        };

        assert!(matches!(
            check(col("missing").eq(1)),
            Err(Error::UnknownColumn { ref column, .. }) if column == "missing"
        ));
        assert!(matches!(
            check(col("names..primary").eq("a")),
            Err(Error::UnknownColumn { .. })
        ));
        assert!(matches!(
            check(col("tags.item").eq("a")),
            Err(Error::InvalidFilter(_))
        ));
        assert!(matches!(
            check(col("geometry").eq("wkb")),
            Err(Error::InvalidFilter(_))
        ));
        assert!(matches!(
            check(col("names").eq("a")),
            Err(Error::InvalidFilter(_))
        ));
        assert!(matches!(
            check(col("level").eq(2.5)),
            Err(Error::InvalidFilter(_))
        ));
        assert!(matches!(
            check(col("level").eq("two")),
            Err(Error::InvalidFilter(_))
        ));
        assert!(matches!(
            check(col("score").gt(f64::NAN)),
            Err(Error::InvalidFilter(_))
        ));
    }

    #[test]
    fn float_signed_zeros_and_nans_agree_between_pruning_and_evaluation() {
        use arrow::array::Float64Array;

        // RG 0: [-0.0, +0.0]
        // RG 1: [1.0, NaN]
        let vals = Float64Array::from(vec![Some(-0.0), Some(0.0), Some(1.0), Some(f64::NAN)]);
        let batch = RecordBatch::try_from_iter([("x", Arc::new(vals) as ArrayRef)]).unwrap();
        let meta = metadata_for(std::slice::from_ref(&batch));
        let rgs = meta.metadata().row_groups();
        assert_eq!(rgs.len(), 2);

        let check = |f: Filter, expected_rows: [bool; 4], expected_rgs: &[usize]| {
            let compiled = f
                .clone()
                .compile(meta.schema(), meta.parquet_schema(), OvertureType::Building)
                .unwrap();
            let kept_rgs: Vec<usize> = rgs
                .iter()
                .enumerate()
                .filter(|(_, rg)| compiled.matches_row_group(rg))
                .map(|(i, _)| i)
                .collect();
            assert_eq!(kept_rgs, expected_rgs, "row groups for {f:?}");
            assert_eq!(
                eval_rows(&meta, &batch, f),
                expected_rows.to_vec(),
                "rows mismatch"
            );
        };

        // Signed zeros match under both `eq` and `in_list` and never satisfy `lt(0.0)`/`ne(0.0)`.
        check(col("x").eq(-0.0), [true, true, false, false], &[0]);
        check(col("x").eq(0.0), [true, true, false, false], &[0]);
        check(col("x").in_list([-0.0]), [true, true, false, false], &[0]);
        check(col("x").lt(0.0), [false, false, false, false], &[]);

        // Hidden NaN in RG 1 (`[1.0, NaN]` has min=max=1.0) must not be pruned under `ne`,
        // `!eq`, `!in_list`, or `!lt`.
        check(col("x").ne(1.0), [true, true, false, true], &[0, 1]);
        check(!col("x").eq(1.0), [true, true, false, true], &[0, 1]);
        check(!col("x").in_list([1.0]), [true, true, false, true], &[0, 1]);
        check(!col("x").lt(2.0), [false, false, false, true], &[0, 1]);

        // Positive comparisons never match NaN, so RG 1 (`min=max=1.0`) still prunes `gt(1.0)`.
        check(col("x").gt(1.0), [false, false, false, false], &[]);
        check(col("x").gte(1.0), [false, false, true, false], &[1]);
        // `!ne(0.0)` on RG 1 (`min=max=1.0`) is false for both `1.0` and `NaN`.
        check(!col("x").ne(0.0), [true, true, false, false], &[0]);
    }
}
