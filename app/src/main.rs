use lib::{*, model::{vieira::*, lee::*}};



fn main() {
    let full: usize = (0..WINDOW11X11.num_windows()).map(|q| WINDOW11X11.len(q)).sum::<usize>() * 2;
    println!(
        "N = {}, w = {}: {} windows, stored {} B vs {} B for the full table ({:.1}% saved)",
        WINDOW11X11.dim(),
        WINDOW11X11.w(),
        WINDOW11X11.num_windows(),
        WINDOW11X11.stored_bytes(),
        full,
        100.0 * (1.0 - WINDOW11X11.stored_bytes() as f64 / full as f64)
    );

    /*
    for q in 0..WINDOW11X11.num_windows() {
        let mut pts = Vec::new();
        WINDOW11X11.iter_win(q, |x, y| pts.push((x, y)));
        println!("q = {q:2} ({} pts): {pts:?}\n", WINDOW11X11.len(q));
    }*/

    let mut windows_res: [i32; WINDOW11X11.num_windows()] = [0; WINDOW11X11.num_windows()];
    //WINDOW11X11.iter_works(&mut windows_res, |x, y, res| *res += 1);

    //println!("{:?}", WINDOW11X11.iter_all(|x, y| print!("({x}, {y}), ")));
    println!("{:?}", windows_res);
    println!("{}", windows_res.iter().max().unwrap());

    //println!("{:?}", WINDOW11X11.pre.iter_all(|x, y| print!("({x}, {y}), ")));

    // constant image -> mean must be 1.0
    //let img = vec![1.0; 32 * 32];
    //println!("mean = {}", WINDOW11X11.mean_at(3, &img, 32, 32, 16, 16));


    /// docs

    let mut points: Vec<Point<i8>> = vec![];
    for i in 0..WINDOW11X11.num_windows() {
        WINDOW11X11.iter_win(i, |x, y| points.push((x as i8, y as i8)));
        println!("{:?}\n", points);

        points.clear();
    }
}