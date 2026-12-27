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
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBox {
    pub xmin: f64,
    pub ymin: f64,
    pub xmax: f64,
    pub ymax: f64,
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

    /// Whether the two boxes overlap. Boxes that only touch at an edge don't
    /// count, the same test overturemaps-py uses.
    pub fn intersects(&self, other: &BBox) -> bool {
        self.xmin < other.xmax
            && self.xmax > other.xmin
            && self.ymin < other.ymax
            && self.ymax > other.ymin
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
}
