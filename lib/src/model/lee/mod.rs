//! Lee et al. (2020) as published.
//!
//! * [`windows`]: [`LeeWindows`] / [`LEE2020`], the paper's windows (Figs. 1–3) as a
//!   [`WindowSet`](crate::model::windows::WindowSet), so every stage and backend runs them;
//! * [`masks`]: the point lists, generated from the figures by `scripts/lee2020_masks.py`;
//! * [`revise`]: the revised centre estimate (Sec. II-B), $K \times K$ with pluggable sorting.
//!
//! The remaining items of this module are earlier experiments, kept for `app`.

pub mod masks;
pub mod revise;
pub mod windows;
pub use windows::{LeeWindows, LEE2020};

pub const DIM : usize = 11;


/// Calculates the number of windows $2 (N - 1)$
pub const fn win_len<const SIZE : usize>() -> usize {
    (SIZE - 1) * 2
}

/// Optimized Memory Window 
pub type HalfWindow<T, const N: usize> = [[T; N / 2 + 1]; N];
/// Max Number of Points
pub type MaxBound<T, const N: usize> = [(T, T); N * (N / 2 + 1)];
pub type WindowPointsRaw<T, const N: usize> = (MaxBound<T, N>, usize);

pub const fn model<const SIZE : usize>(matrix: HalfWindow<bool, SIZE>) -> WindowPointsRaw<isize, SIZE> {
    let mut coords: [(isize, isize); SIZE * (SIZE / 2 + 1)] = [(0, 0); SIZE * (SIZE / 2 + 1)];

    let (mut i, mut j, mut c) = (0, 0, 0);

    while i < SIZE {
        while j < SIZE / 2 + 1 {
            if matrix[i][j] {
                coords[c] = (i as isize - (SIZE / 2) as isize, j as isize);
                /*
                    if coords[c].0 > 0 {
                        coords[c].0 -= 1;
                    }
                    else {
                        coords[c].0 += 1;
                    }

                */
                c += 1;
            }
            j += 1;
        }
        j = 0;
        i += 1;
    }


    (coords, c)
}

pub const SUB_DIM: usize = 9;

pub const SUB_WINDOW_PROTO: (HalfWindow<bool, SUB_DIM>, HalfWindow<bool, SUB_DIM>) = (
    [
        [true , true , false, false, false],
        [true , true , false, false, false],
        [true , true , false, false, false],
        [true , true , false, false, false],
        [true , true , false, false, false],
        [true , true , true , false, false],
        [true , true , true , false, false],
        [true , true , true , true , false],
        [true , true,  true , true , true],
    ],
    [
        [true , true , true , true , true],
        [true , true , true , true , true],
        [true , true , true , true , false],
        [true , true , true , false, false],
        [true , true , false, false, false],
        [true , true , false, false, false],
        [true , false, false, false, false],
        [true , false, false, false, false],
        [true , false, false, false, false],
    ]
);

pub const SUB_WINDOW_RAW: (WindowPointsRaw<isize, SUB_DIM>,  WindowPointsRaw<isize, SUB_DIM>)= (model::<SUB_DIM>(SUB_WINDOW_PROTO.0), model::<SUB_DIM>(SUB_WINDOW_PROTO.1));