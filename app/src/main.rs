use hdf5_pure::{File, DType};
use opencv::{prelude::*, core::{Mat}, highgui};

use std::error::Error;

//const H5_FILE : &str = "inputs/swiss_alps.h5";
//const DATASET : &str = "/science/LSAR/RIFG/swaths/frequencyA/interferogram/HH/wrappedInterferogram";
//const DATASET : &str = "/science/LSAR/RIFG/swaths/frequencyA/interferogram/HH/coherenceMagnitude";

const H5_FILE : &str = "inputs/phi_raster_noisy.h5";
const DATASET : &str = "/data";

/*
#[derive(Debug, Clone, Copy)]
struct Pixel {
    r: f32,
    i: f32   
}
*/

const WCK : [[f64; 11]; 11] = lib::wck_matrix::<11>();

fn main() -> Result<(), Box<dyn Error>> {

    println!("{:?}", WCK);

    let file = File::open(H5_FILE).unwrap();
    let dataset = file.dataset(DATASET).unwrap();

    match dataset.dtype()? {
        DType::Compound(fields) => {
            for (name, dtype) in fields {
                println!("Field name: {}, Type: {:?}", name, dtype);
            }
        }
        other => {
            println!("This dataset is not a compound type. Found: {:?}", other);
        }
    }

    let (width, height): (i32, i32) = (dataset.shape()?[0] as i32, dataset.shape()?[1] as i32);
    println!("W: {}, H: {}", width, height);

    let bytes : Vec<f32> = dataset.read_f32()?;


    let mat = Mat::from_slice(&bytes)?;
    let img = mat.reshape(1, height)?;

    let _ = highgui::imshow("Hello", &img);        
    let _ = highgui::wait_key(0);


    Ok(())
}
