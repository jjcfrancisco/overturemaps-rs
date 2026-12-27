use std::fmt;
use std::str::FromStr;

use crate::{Error, Result};

/// An Overture feature type, such as `building` or `place`.
///
/// Each type belongs to one theme, which is part of its path in the bucket
/// (`release/<release>/theme=<theme>/type=<type>/`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum OvertureType {
    Address,
    Bathymetry,
    Building,
    BuildingPart,
    Connector,
    Division,
    DivisionArea,
    DivisionBoundary,
    Infrastructure,
    Land,
    LandCover,
    LandUse,
    Place,
    Segment,
    Water,
}

const ALL_TYPES: [OvertureType; 15] = [
    OvertureType::Address,
    OvertureType::Bathymetry,
    OvertureType::Building,
    OvertureType::BuildingPart,
    OvertureType::Connector,
    OvertureType::Division,
    OvertureType::DivisionArea,
    OvertureType::DivisionBoundary,
    OvertureType::Infrastructure,
    OvertureType::Land,
    OvertureType::LandCover,
    OvertureType::LandUse,
    OvertureType::Place,
    OvertureType::Segment,
    OvertureType::Water,
];

impl OvertureType {
    /// Every type this crate knows about.
    pub fn all() -> &'static [OvertureType] {
        &ALL_TYPES
    }

    /// The type's name as used in the bucket and the STAC index, e.g. `"building_part"`.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Address => "address",
            Self::Bathymetry => "bathymetry",
            Self::Building => "building",
            Self::BuildingPart => "building_part",
            Self::Connector => "connector",
            Self::Division => "division",
            Self::DivisionArea => "division_area",
            Self::DivisionBoundary => "division_boundary",
            Self::Infrastructure => "infrastructure",
            Self::Land => "land",
            Self::LandCover => "land_cover",
            Self::LandUse => "land_use",
            Self::Place => "place",
            Self::Segment => "segment",
            Self::Water => "water",
        }
    }

    /// The theme the type belongs to, e.g. `"buildings"` for [`OvertureType::BuildingPart`].
    pub fn theme(&self) -> &'static str {
        match self {
            Self::Address => "addresses",
            Self::Bathymetry
            | Self::Infrastructure
            | Self::Land
            | Self::LandCover
            | Self::LandUse
            | Self::Water => "base",
            Self::Building | Self::BuildingPart => "buildings",
            Self::Division | Self::DivisionArea | Self::DivisionBoundary => "divisions",
            Self::Place => "places",
            Self::Segment | Self::Connector => "transportation",
        }
    }
}

impl fmt::Display for OvertureType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OvertureType {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        ALL_TYPES
            .iter()
            .copied()
            .find(|t| t.as_str() == s)
            .ok_or_else(|| Error::UnknownType(s.to_string()))
    }
}

/// A bounding box in WGS84 longitude and latitude.
///
/// Build one with [`BBox::new`], which rejects non-finite or inverted bounds.
///
/// ```compile_fail
/// let b = overturemaps::BBox { xmin: f64::NAN, ymin: 0.0, xmax: 1.0, ymax: 1.0 };
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBox {
    pub(crate) xmin: f64,
    pub(crate) ymin: f64,
    pub(crate) xmax: f64,
    pub(crate) ymax: f64,
}

impl BBox {
    /// Create a bounding box, checking that every value is finite and that
    /// `xmin <= xmax` and `ymin <= ymax`.
    pub fn new(xmin: f64, ymin: f64, xmax: f64, ymax: f64) -> Result<Self> {
        if ![xmin, ymin, xmax, ymax].iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidBBox("values must be finite".into()));
        }
        if xmin > xmax {
            return Err(Error::InvalidBBox(format!("xmin {xmin} > xmax {xmax}")));
        }
        if ymin > ymax {
            return Err(Error::InvalidBBox(format!("ymin {ymin} > ymax {ymax}")));
        }
        Ok(Self {
            xmin,
            ymin,
            xmax,
            ymax,
        })
    }

    /// Minimum longitude.
    pub fn xmin(&self) -> f64 {
        self.xmin
    }

    /// Minimum latitude.
    pub fn ymin(&self) -> f64 {
        self.ymin
    }

    /// Maximum longitude.
    pub fn xmax(&self) -> f64 {
        self.xmax
    }

    /// Maximum latitude.
    pub fn ymax(&self) -> f64 {
        self.ymax
    }

    /// Whether the two boxes overlap. Boxes that only touch at an edge don't
    /// count.
    pub fn intersects(&self, other: &BBox) -> bool {
        self.xmin < other.xmax
            && self.xmax > other.xmin
            && self.ymin < other.ymax
            && self.ymax > other.ymin
    }
}

/// Converts through [`BBox::new`], so non-finite values are rejected.
///
/// [`geo_types::Rect::new`] already orders each corner's coordinates, so a
/// `Rect` never has inverted bounds.
///
/// ```
/// use geo_types::{Rect, coord};
/// use overturemaps::BBox;
///
/// let rect = Rect::new(coord! { x: -0.13, y: 51.50 }, coord! { x: -0.12, y: 51.51 });
/// let bbox = BBox::try_from(rect).unwrap();
/// assert_eq!(bbox.xmin(), -0.13);
/// ```
#[cfg(feature = "geo-types")]
#[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
impl TryFrom<geo_types::Rect<f64>> for BBox {
    type Error = Error;

    fn try_from(rect: geo_types::Rect<f64>) -> Result<Self> {
        let (min, max) = (rect.min(), rect.max());
        Self::new(min.x, min.y, max.x, max.y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_round_trips_through_str() {
        for t in OvertureType::all() {
            assert_eq!(t.as_str().parse::<OvertureType>().unwrap(), *t);
        }
        assert!(matches!(
            "buildings".parse::<OvertureType>(),
            Err(Error::UnknownType(s)) if s == "buildings"
        ));
    }

    #[test]
    fn bbox_validation() {
        assert!(BBox::new(0.0, 0.0, 1.0, 1.0).is_ok());
        assert!(BBox::new(1.0, 1.0, 1.0, 1.0).is_ok());
        assert!(BBox::new(2.0, 0.0, 1.0, 1.0).is_err());
        assert!(BBox::new(0.0, 2.0, 1.0, 1.0).is_err());
        assert!(BBox::new(f64::NAN, 0.0, 1.0, 1.0).is_err());
    }

    #[test]
    fn bbox_intersects_excludes_touching_edges() {
        let a = BBox::new(0.0, 0.0, 1.0, 1.0).unwrap();
        assert!(a.intersects(&BBox::new(0.5, 0.5, 2.0, 2.0).unwrap()));
        assert!(!a.intersects(&BBox::new(1.0, 0.0, 2.0, 1.0).unwrap()));
        assert!(!a.intersects(&BBox::new(5.0, 5.0, 6.0, 6.0).unwrap()));
    }

    #[cfg(feature = "geo-types")]
    #[test]
    fn bbox_from_geo_types_rect() {
        use geo_types::{Rect, coord};

        let rect = Rect::new(coord! { x: 3.0, y: 4.0 }, coord! { x: 1.0, y: 2.0 });
        assert_eq!(
            BBox::try_from(rect).unwrap(),
            BBox::new(1.0, 2.0, 3.0, 4.0).unwrap()
        );

        let rect = Rect::new(coord! { x: f64::NAN, y: 0.0 }, coord! { x: 1.0, y: 1.0 });
        assert!(matches!(BBox::try_from(rect), Err(Error::InvalidBBox(_))));
        let rect = Rect::new(
            coord! { x: 0.0, y: 0.0 },
            coord! { x: f64::INFINITY, y: 1.0 },
        );
        assert!(matches!(BBox::try_from(rect), Err(Error::InvalidBBox(_))));
    }
}
