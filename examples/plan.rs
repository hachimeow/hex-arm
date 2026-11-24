//! Offline Firefly planning check using the supplied product directories.
use hex_arm::{
    ArmModel, AxisLimits, CartesianTarget, Description, IkOptions, Isometry3, JointState,
    LinearOptions, ToolModel, hardware::firefly_y6_bare,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let directory = args
        .next()
        .ok_or("usage: plan <firefly-product-dir> [gp80-or-gr80-product-dir]")?;
    let description = Description::from_product_dir(directory)?;
    let tool = args.next();
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    let (arm, limits) = if let Some(tool) = tool {
        let mut arm = ArmModel::new(description)?;
        arm.set_tool(Some(ToolModel::closed_gripper(
            tool,
            Isometry3::identity(),
        )?));
        let limits = vec![
            AxisLimits {
                velocity: 0.5,
                acceleration: 1.0,
                jerk: 4.0,
            };
            arm.dof()
        ];
        (arm, limits)
    } else {
        (
            firefly_y6_bare::model(description)?,
            firefly_y6_bare::planning_limits([4.; 6]).to_vec(),
        )
    };
    let start = JointState::at_rest(&[0.1, -0.5, 1.2, 0.1, -0.2, 0.2]);
    let mut target = arm.tcp_pose(&start.position)?;
    target.translation.x += 0.025;
    let path = arm.plan_to(
        &start,
        CartesianTarget::Pose(target),
        &limits,
        IkOptions::default(),
    )?;
    let end = path.sample(path.duration_s())?;
    let achieved = arm.tcp_pose(&end.position)?;
    println!(
        "TCP {}: duration {:.4} s, final joints (rad) {:?}",
        arm.tcp_name(),
        path.duration_s(),
        end.position
    );
    println!(
        "Endpoint residual {:.6} m / {:.6} rad, initial gravity (Nm) {:?}",
        (achieved.translation.vector - target.translation.vector).norm(),
        achieved.rotation.angle_to(&target.rotation),
        arm.gravity_effort(&start.position)?
    );
    let line = arm.plan_linear(
        &start,
        target,
        &limits,
        IkOptions::default(),
        LinearOptions::default(),
    )?;
    println!("TCP line +25 mm along base X: {:.4} s", line.duration_s());
    Ok(())
}
