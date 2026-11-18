pub const DIM : usize = 11;

pub const fn win_len<const SIZE : usize>() -> usize {
    (SIZE - 1) * 2
}

pub const fn model<const SIZE : usize>(matrix: [[bool; SIZE / 2]; SIZE / 2]) -> ([(usize, usize); SIZE], usize){
    let mut coords: [(usize, usize); SIZE] = [(0, 0); SIZE];

    let (mut i, mut j, mut c) = (0, 0, 0);

    while i < SIZE / 2 {
        while j < SIZE / 2 {
            if matrix[i][j] {
                coords[c] = (i + SIZE / 2, j + SIZE / 2);
                c += 1;
            }
            j += 1;
        }
        j = 0;
        i += 1;
    }


    (coords, c)
}


pub const WINDOWS: [bool; win_len::<DIM>()] = [true; 20];