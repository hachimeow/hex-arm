//! Compare the two IK solvers on the same known-reachable product poses and seed budgets.
use hex_arm::{ArmModel, CartesianTarget, Description, IkOptions, Isometry3, JointSpec, ToolModel};
use k::prelude::InverseKinematicsSolver;
use std::{path::PathBuf, time::Instant};

fn k_pose(pose: Isometry3<f64>) -> k::Isometry3<f64> {
    let translation = pose.translation.vector;
    let rotation = pose.rotation.scaled_axis();
    k::Isometry3::new(
        k::Vector3::new(translation.x, translation.y, translation.z),
        k::Vector3::new(rotation.x, rotation.y, rotation.z),
    )
}

fn initial_guess(
    seed: &[f64],
    joints: &[JointSpec],
    attempt: usize,
    options: IkOptions,
    restarts: &mut fastrand::Rng,
) -> Vec<f64> {
    seed.iter()
        .zip(joints)
        .enumerate()
        .map(|(i, (&start, joint))| match attempt {
            0 => start,
            1 | 2 => {
                let sign = if (i + attempt) % 2 == 0 { 1.0 } else { -1.0 };
                let center = 0.5 * (joint.lower + joint.upper);
                (0.5 * (start + center) + sign * options.max_step).clamp(joint.lower, joint.upper)
            }
            _ => {
                let t = restarts.f64();
                (1.0 - t) * joint.lower + t * joint.upper
            }
        })
        .collect()
}

#[derive(Default)]
struct Stats {
    elapsed_us: Vec<u128>,
    reached: usize,
}

impl Stats {
    fn record(&mut self, began: Instant, reached: bool) {
        self.elapsed_us.push(began.elapsed().as_micros());
        self.reached += usize::from(reached);
    }

    fn print(&mut self, name: &str) {
        self.elapsed_us.sort_unstable();
        let count = self.elapsed_us.len();
        let p99 = self.elapsed_us[(count * 99).div_ceil(100) - 1];
        println!("{name} reached {}/{count}, p99 {p99} µs", self.reached);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let products = PathBuf::from(
        args.next()
            .ok_or("usage: compare-ik <products> [sample-seed]")?,
    );
    let sample_seed = args
        .next()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(17_u64);
    for mounted in [false, true] {
        let mut arm = ArmModel::new(Description::from_product_dir(products.join("firefly_y6"))?)?;
        if mounted {
            arm.set_tool(Some(ToolModel::gp80(
                products.join("gp80"),
                Isometry3::identity(),
                0.04,
            )?));
        }
        let chain = k::Chain::<f64>::from_urdf_file(
            products.join("firefly_y6/urdf/xpkg_urdf_firefly_y6.urdf"),
        )?;
        let mount = arm
            .tool()
            .map(ToolModel::flange_to_tcp)
            .unwrap_or_else(Isometry3::identity);
        let tcp = k::NodeBuilder::new()
            .name("installed_tcp")
            .joint_type(k::JointType::Fixed)
            .origin(k_pose(mount))
            .into_node();
        tcp.set_parent(
            chain
                .find_link(arm.flange_name())
                .ok_or("missing flange link")?,
        );
        let serial = k::SerialChain::from_end(&tcp);
        let options = IkOptions::default();
        let solver = k::JacobianIkSolver::new(
            options.position_tolerance_m,
            options.orientation_tolerance_rad,
            0.5,
            options.max_iterations,
        );
        let mut driver = Stats::default();
        let mut openrr = Stats::default();
        let mut random = sample_seed;
        let mut next = || {
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
            (random >> 11) as f64 / (1_u64 << 53) as f64
        };
        for i in 0..64 {
            let q: Vec<_> = arm
                .joints()
                .iter()
                .enumerate()
                .map(|(j, joint)| {
                    let fraction = if i % 4 == 3 && j == i % 6 {
                        0.995
                    } else {
                        0.02 + 0.96 * next()
                    };
                    joint.lower + fraction * (joint.upper - joint.lower)
                })
                .collect();
            let seed: Vec<_> = arm
                .joints()
                .iter()
                .zip(&q)
                .map(|(joint, &q)| {
                    if i % 4 == 2 {
                        return 0.0;
                    }
                    let spread = if i % 4 == 1 { 1.2 } else { 0.16 };
                    (q + (next() - 0.5) * spread).clamp(joint.lower, joint.upper)
                })
                .collect();
            let pose = arm.tcp_pose(&q)?;
            let desired = k_pose(pose);
            serial.set_joint_positions(&q)?;
            let reference = serial.end_transform();
            assert!((reference.translation.vector - desired.translation.vector).norm() < 1e-6);
            assert!(reference.rotation.angle_to(&desired.rotation) < 1e-6);
            for full in [false, true] {
                let reached = |q: &[f64]| {
                    arm.tcp_pose(q).is_ok_and(|p| {
                        (p.translation.vector - pose.translation.vector).norm()
                            <= options.position_tolerance_m
                            && (!full
                                || p.rotation.angle_to(&pose.rotation)
                                    <= options.orientation_tolerance_rad)
                    })
                };
                let target = if full {
                    CartesianTarget::Pose(pose)
                } else {
                    CartesianTarget::Position(pose.translation.vector.into())
                };
                let began = Instant::now();
                let success = arm
                    .inverse(target, &seed, options)
                    .is_ok_and(|q| reached(&q));
                driver.record(began, success);

                let constraints = k::Constraints {
                    rotation_x: full,
                    rotation_y: full,
                    rotation_z: full,
                    ..Default::default()
                };
                let began = Instant::now();
                let mut restarts = fastrand::Rng::with_seed(17);
                let mut success = false;
                for attempt in 0..7 {
                    let initial =
                        initial_guess(&seed, arm.joints(), attempt, options, &mut restarts);
                    serial.set_joint_positions(&initial)?;
                    if solver
                        .solve_with_constraints(&serial, &desired, &constraints)
                        .is_ok()
                        && reached(&serial.joint_positions())
                    {
                        success = true;
                        break;
                    }
                }
                openrr.record(began, success);
            }
        }
        println!("GP80 mounted = {mounted}, sample seed = {sample_seed}");
        driver.print("hex-arm");
        openrr.print("OpenRR k");
    }
    Ok(())
}
