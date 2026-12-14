// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

/// The private terminal trials share the same selected-tree control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::vardct) enum Policy {
    Control,
    Bands,
    Learned,
    BandsLearned,
    SourceBandsLearned { x_step: bool, flatten: bool },
    BandsLearnedPolish,
    BandsLearnedSmoothing,
    BandsLearnedPredictor,
    X,
    XLearned,
    XBandsLearned,
    Correlations,
    CorrelationsXBandsLearned,
    SourceOrder,
}

impl Policy {
    pub(in crate::vardct) fn from_env() -> Option<Self> {
        match std::env::var("IMAZEN_JXLRDO_ADAPTIVE_DC").as_deref() {
            Ok("source-order-v1") => Some(Self::SourceOrder),
            Ok("control-v1") => Some(Self::Control),
            Ok("bands-v1") => Some(Self::Bands),
            Ok("learned-v1") => Some(Self::Learned),
            Ok("bands-learned-v1") => Some(Self::BandsLearned),
            Ok("source-bands-learned-v1") => Some(Self::SourceBandsLearned {
                x_step: false,
                flatten: false,
            }),
            Ok("x-source-bands-learned-v1") => Some(Self::SourceBandsLearned {
                x_step: true,
                flatten: false,
            }),
            Ok("x-source-flat-bands-learned-v1") => Some(Self::SourceBandsLearned {
                x_step: true,
                flatten: true,
            }),
            Ok("bands-learned-polish-v1") => Some(Self::BandsLearnedPolish),
            Ok("bands-learned-smoothing-v1") => Some(Self::BandsLearnedSmoothing),
            Ok("bands-learned-predictor-v1") => Some(Self::BandsLearnedPredictor),
            Ok("x-step-v1") => Some(Self::X),
            Ok("x-learned-v1") => Some(Self::XLearned),
            Ok("x-bands-learned-v1") => Some(Self::XBandsLearned),
            Ok("correlations-v1") => Some(Self::Correlations),
            Ok("cfl-x-bands-learned-v1") => Some(Self::CorrelationsXBandsLearned),
            Err(std::env::VarError::NotPresent) if cfg!(feature = "adaptive-rdo") => {
                Some(Self::BandsLearned)
            }
            _ => None,
        }
    }

    pub(in crate::vardct) fn early_lattice(self) -> bool {
        matches!(self, Self::SourceOrder)
    }

    #[cfg(feature = "__internal_recon_hook")]
    pub(in crate::vardct) fn source_bands(self) -> bool {
        matches!(self, Self::SourceBandsLearned { .. })
    }

    #[cfg(all(feature = "ssim2-loop", feature = "__internal_recon_hook"))]
    pub(in crate::vardct) fn flatten(self) -> bool {
        matches!(self, Self::SourceBandsLearned { flatten: true, .. })
    }

    pub(in crate::vardct) fn correlations(self) -> bool {
        matches!(
            self,
            Self::Correlations | Self::CorrelationsXBandsLearned | Self::SourceOrder
        )
    }

    pub(in crate::vardct) fn x_step(self) -> bool {
        matches!(
            self,
            Self::X
                | Self::XLearned
                | Self::XBandsLearned
                | Self::CorrelationsXBandsLearned
                | Self::SourceOrder
                | Self::SourceBandsLearned { x_step: true, .. }
        )
    }

    #[cfg(feature = "__internal_recon_hook")]
    pub(in crate::vardct) fn chroma_bands(self) -> bool {
        matches!(
            self,
            Self::Bands
                | Self::BandsLearned
                | Self::SourceBandsLearned { .. }
                | Self::BandsLearnedPolish
                | Self::BandsLearnedSmoothing
                | Self::BandsLearnedPredictor
                | Self::XBandsLearned
                | Self::CorrelationsXBandsLearned
                | Self::SourceOrder
        )
    }

    #[cfg(all(feature = "ssim2-loop", feature = "__internal_recon_hook"))]
    pub(in crate::vardct) fn learned(self) -> bool {
        matches!(
            self,
            Self::Learned
                | Self::BandsLearned
                | Self::SourceBandsLearned { .. }
                | Self::BandsLearnedPolish
                | Self::BandsLearnedSmoothing
                | Self::BandsLearnedPredictor
                | Self::XLearned
                | Self::XBandsLearned
                | Self::CorrelationsXBandsLearned
                | Self::SourceOrder
        )
    }

    #[cfg(all(feature = "ssim2-loop", feature = "__internal_recon_hook"))]
    pub(in crate::vardct) fn polish(self) -> bool {
        matches!(self, Self::BandsLearnedPolish)
    }

    pub(in crate::vardct) fn smoothing(self) -> bool {
        matches!(self, Self::BandsLearnedSmoothing | Self::SourceOrder)
    }

    #[cfg(all(feature = "ssim2-loop", feature = "__internal_recon_hook"))]
    pub(in crate::vardct) fn predictor(self) -> bool {
        matches!(self, Self::BandsLearnedPredictor)
    }
}
