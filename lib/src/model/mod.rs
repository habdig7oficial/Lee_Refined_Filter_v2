//! Window models and the window-selection stages of the refined Lee filter.
//!
//! | module | contents |
//! |---|---|
//! | [`windows`] | [`WindowSet`](windows::WindowSet): what the pipeline needs from a model; [`IdwAngle`](windows::IdwAngle), [`WithIdw`](windows::WithIdw) |
//! | [`vieira`] | geometric windows built at compile time (strips, bow-tie sectors), doubled-angle IDW |
//! | [`lee`] | the windows of Lee et al. (2020) as drawn in the paper, literal eq. 9 |
//! | [`coarse`] | coarse step: best preprocessing window per centre (shared-point atoms) |
//! | [`refine`] | IDW refinement of the window angle (eqs. 8–11) |
//! | [`select`] | directional vs. omnidirectional window per centre |
//! | [`fringe`] | local fringe rate $\hat k$ (input of the adaptive strip width) |
//! | [`mmse`] | sigma-range pixel selection and MMSE estimate of the filtered phase (eqs. 3–7) |
//!
//! The stages are generic over the window set and monomorphised, so there is no dynamic
//! dispatch in the hot loops.
pub mod coarse;
pub mod fringe;
pub mod lee;
pub mod mmse;
pub mod refine;
pub mod select;
pub mod vieira;
pub mod windows;
