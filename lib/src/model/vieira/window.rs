//! [`Window`]: a [`MaskList`] together with its parameters, and the predefined windows.

use std::ops::Deref;

use super::{MaskList, PRE_THICKNESS, total_pre_count};

/// Stores all the data that makes a window.
///
/// * `dim`: $N$ of the $N \times N$ window;
/// * `w`: strip width $w$;
/// * `mask`: the [`MaskList`] itself (reachable through `Deref`).
pub struct Window<const N: usize, const PP: usize> {
    dim: usize,
    w: f64,
    mask: MaskList<N, PP>
}

impl<const N: usize, const PP: usize> Window<N, PP> {
    pub const fn new(w: f64, mask: MaskList<N, PP>) -> Self {
        Self {
            dim: N,
            w,
            mask
        } 
    }
    pub const fn dim(&self) -> usize { self.dim }
    pub const fn w(&self) -> f64 { self.w }

    pub const fn num_windows(&self) -> usize {
        self.mask.num_windows()
    }
}  

/// Dereferences `Window<N, PP>` into `MaskList<N, PP>`, giving direct access to its methods.
impl<const N: usize, const PP: usize> Deref for Window<N, PP> {
    type Target = MaskList<N, PP>;

    fn deref(&self) -> &Self::Target {
        &self.mask
    }
}

/// Makes a new [`Window`]: `make_window!(n, w)` or `make_window!(n, w, t)`.
#[macro_export]
macro_rules! make_window {
    ($n: expr, $w: expr) => {
        $crate::model::vieira::Window::new($w, $crate::mask_list!($n, $w))
    };
    ($n: expr, $w: expr, $t: expr) => {
        $crate::model::vieira::Window::new($w, $crate::mask_list!($n, $w, $t))
    };
}

/// Premask points (origin included) of the predefined $11\times11$ window.
pub const PRE_POINTS_11X11: usize = total_pre_count::<11>(PRE_THICKNESS);
/// Premask points (origin included) of the predefined $9\times9$ window.
pub const PRE_POINTS_9X9: usize = total_pre_count::<9>(PRE_THICKNESS);

/// Predefined $11\times11$ window
///
/// # $11 \times 11$ Windows 
/// ![# $11 \times 11$](../../../../window11x11.png)
/// # $11 \times 11$ Pre Windows
/// ![# $11 \times 11$](../../../../window11x11_pre.png)
pub const WINDOW11X11: Window<11, PRE_POINTS_11X11> = make_window!(11, 3.0);
/// Predefined $9\times9$ window
///
/// # $9 \times 9$ Windows 
/// ![# $9 \times 9$](../../../../window9x9.png)
/// # $9 \times 9$ Pre Windows
/// ![$9 \times 9$](../../../../window9x9_pre.png)
pub const WINDOW9X9: Window<9, PRE_POINTS_9X9> = make_window!(9, 3.0);

/// The default window set: vieira $9 \times 9$. Equally accurate as the paper's windows and as
/// $11 \times 11$ in direction (`model_comparison.md`) and in the filtered phase
/// (`filter_validation.md`), and the fastest on the CPU and in Burn.
pub const DEFAULT_WINDOW: Window<9, PRE_POINTS_9X9> = WINDOW9X9;
