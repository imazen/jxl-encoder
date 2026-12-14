//! Test SSIMULACRA2 with 300x300 images
mod ssim2_compat;

fn main() {
    let width = 300;
    let height = 300;

    // Create original horizontal gradient
    let original: Vec<[f32; 3]> = (0..(width * height))
        .map(|i| {
            let x = i % width;
            let val = (x * 255 / width) as f32 / 255.0;
            [val, val, val]
        })
        .collect();

    // Create decoded with ~4% RMSE (matching test)
    let decoded: Vec<[f32; 3]> = (0..(width * height))
        .map(|i| {
            let x = i % width;
            let y = i / width;
            let base_val = (x * 255 / width) as f32 / 255.0;
            // Add random-ish error to get ~4% RMSE
            let noise = ((x * 37 + y * 13) % 100) as f32 / 100.0 * 0.1 - 0.05;
            let val = (base_val + noise).clamp(0.0, 1.0);
            [val, val, val]
        })
        .collect();

    // Compute stats
    let mut diff_sq_sum = 0.0f64;
    for (o, d) in original.iter().zip(decoded.iter()) {
        diff_sq_sum += ((o[0] - d[0]) as f64).powi(2);
    }
    let rmse = (diff_sq_sum / (width * height) as f64).sqrt();
    println!("RMSE: {:.4}", rmse);

    let ssim2 =
        ssim2_compat::compute_encoded_rgbf32_ssimulacra2(&original, &decoded, width, height)
            .expect("SSIM2 failed");
    println!("SSIM2 with noise: {:.2}", ssim2);

    // Now test with identical images - should be 100
    let ssim2_identical =
        ssim2_compat::compute_encoded_rgbf32_ssimulacra2(&original, &original, width, height)
            .expect("SSIM2 failed");
    println!("SSIM2 identical: {:.2}", ssim2_identical);
}
