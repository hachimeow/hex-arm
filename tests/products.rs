//! Product regressions use the canonical product directories supplied by the caller.
use hex_arm::{
    ArmModel, AxisLimits, CartesianTarget, Description, IkOptions, Isometry3, JointState,
    LinearOptions, Point3, ToolModel, Vector3, nalgebra::UnitQuaternion,
};
use std::path::PathBuf;

fn products() -> PathBuf {
    std::env::var_os("HEX_ARM_PRODUCTS")
        .expect("set HEX_ARM_PRODUCTS to hex-descriptions/products")
        .into()
}

const Q: [f64; 6] = [0.1, -0.5, 1.2, 0.1, -0.2, 0.2];

fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    assert!(
        actual
            .iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() <= tolerance),
        "{actual:?} vs {expected:?}"
    );
}

#[test]
#[ignore = "requires HEX_ARM_PRODUCTS with Firefly Y6 and GP80 product descriptions"]
fn y6_gp80_matches_orocos_kdl_across_tool_changes() {
    let dir = products();
    let mut arm =
        ArmModel::new(Description::from_product_dir(dir.join("firefly_y6")).unwrap()).unwrap();
    // Independent Orocos KDL ChainDynParam and ChainFkSolverPos_recursive, SI units.
    let bare = [
        0.,
        1.466806246,
        -1.768634080,
        -0.194982130,
        0.004697270,
        -0.000010141,
    ];
    close(&arm.gravity_effort(&Q).unwrap(), &bare, 3e-6);
    close(
        arm.flange_pose(&Q).unwrap().translation.vector.as_slice(),
        &[0.072739377, 0.000509609, 0.683583769],
        3e-7,
    );
    let rot = arm.flange_pose(&Q).unwrap().rotation;
    close(
        rot.quaternion().coords.as_slice(),
        &[0.111203321, 0.382392915, 0.098513583, 0.911978374],
        3e-7,
    );
    arm.set_tool(Some(
        ToolModel::gp80(dir.join("gp80"), Isometry3::identity(), 0.).unwrap(),
    ));
    assert_eq!(arm.dof(), 6);
    assert_eq!(arm.tcp_name(), "tcp");
    close(
        arm.tcp_pose(&Q).unwrap().translation.vector.as_slice(),
        &[0.166258544, -0.016063864, 0.772350234],
        3e-7,
    );
    close(
        &arm.gravity_effort(&Q).unwrap(),
        &[
            0.,
            1.051803826,
            -2.841924428,
            -0.702058053,
            0.057942292,
            -0.000109678,
        ],
        3e-6,
    );
    arm.set_payload(0.25, Point3::new(0.02, -0.01, 0.03))
        .unwrap();
    arm.set_gravity(Vector3::new(1.4, -2., -9.4)).unwrap();
    let closed = arm.gravity_effort(&Q).unwrap();
    arm.tool_mut().unwrap().set_positions(&[0.03825]).unwrap();
    let opened = arm.gravity_effort(&Q).unwrap();
    close(
        &opened,
        &[
            0.011179160,
            -1.186506060,
            -4.287048956,
            -1.318230108,
            0.300798936,
            0.006218315,
        ],
        3e-6,
    );
    assert_ne!(closed, opened);
    arm.set_tool(None);
    arm.set_gravity(Vector3::new(0., 0., -9.80665)).unwrap();
    close(&arm.gravity_effort(&Q).unwrap(), &bare, 3e-6);
    assert_eq!(arm.tcp_name(), "link_6");
}

#[test]
#[ignore = "requires HEX_ARM_PRODUCTS with Firefly Y6, GP80 and GR80 product descriptions"]
fn endpoint_and_linear_plans_for_bare_and_mounted_y6() {
    let dir = products();
    let mut arm =
        ArmModel::new(Description::from_product_dir(dir.join("firefly_y6")).unwrap()).unwrap();
    let limits = [AxisLimits {
        velocity: 0.5,
        acceleration: 1.,
        jerk: 4.,
    }; 6];
    let start = JointState::at_rest(&Q);
    let options = LinearOptions::default();
    let mount = Isometry3::identity();
    let gr80 = ToolModel::gr80(dir.join("gr80"), mount, 0.3).unwrap();
    assert_eq!(gr80.joints()[0].name, "jaw_joint1");
    assert_eq!(gr80.positions(), &[0.3]);
    assert!(ToolModel::gr80(dir.join("gp80"), mount, 0.).is_err());
    assert!(ToolModel::gp80(dir.join("gr80"), mount, 0.).is_err());
    assert!(ToolModel::gr80(dir.join("gr80"), mount, 0.61).is_err());
    for tool in [
        None,
        Some(ToolModel::gp80(dir.join("gp80"), mount, 0.04).unwrap()),
        Some(gr80),
    ] {
        arm.set_tool(tool);
        assert_eq!(arm.dof(), 6);
        let initial = arm.tcp_pose(&Q).unwrap();
        for (distance, angle) in [(0.025, 0.), (0., 0.12), (0.025, 0.06), (0., 0.)] {
            let mut target = initial;
            target.translation.x += distance;
            target.rotation *= UnitQuaternion::from_axis_angle(&Vector3::z_axis(), angle);
            let ptp = arm
                .plan_to(
                    &start,
                    CartesianTarget::Pose(target),
                    &limits,
                    IkOptions::default(),
                )
                .unwrap();
            let q_end = ptp.sample(ptp.duration_s()).unwrap().position;
            let end = arm.tcp_pose(&q_end).unwrap();
            assert!((end.translation.vector - target.translation.vector).norm() <= 1e-5);
            assert!(end.rotation.angle_to(&target.rotation) <= 1e-4);
            let path = arm
                .plan_linear(&start, target, &limits, IkOptions::default(), options)
                .unwrap();
            let mut prev = initial;
            let mut previous_acceleration = start.acceleration.clone();
            let dt = path.duration_s() / 300.;
            for n in 1..=300 {
                let state = path.sample(dt * n as f64).unwrap();
                let p = arm.tcp_pose(&state.position).unwrap();
                let u = if distance > 0. {
                    ((p.translation.x - initial.translation.x) / distance).clamp(0., 1.)
                } else if angle > 0. {
                    (p.rotation.angle_to(&initial.rotation) / angle).clamp(0., 1.)
                } else {
                    0.
                };
                let expected = initial.translation.vector
                    + (target.translation.vector - initial.translation.vector) * u;
                assert!((p.translation.vector - expected).norm() <= options.position_tolerance_m);
                assert!(
                    p.rotation
                        .angle_to(&initial.rotation.slerp(&target.rotation, u))
                        <= options.orientation_tolerance_rad
                );
                assert!(
                    (p.translation.vector - prev.translation.vector).norm()
                        <= dt * options.translation_speed_m_s + 3e-7
                );
                assert!(
                    p.rotation.angle_to(&prev.rotation) <= dt * options.rotation_speed_rad_s + 3e-7
                );
                for (i, j) in arm.joints().iter().enumerate() {
                    assert!((j.lower..=j.upper).contains(&state.position[i]));
                    assert!(state.velocity[i].abs() <= limits[i].velocity + 1e-9);
                    assert!(state.acceleration[i].abs() <= limits[i].acceleration + 1e-9);
                    assert!(
                        (state.acceleration[i] - previous_acceleration[i]).abs()
                            <= dt * limits[i].jerk + 1e-9
                    );
                }
                previous_acceleration = state.acceleration;
                prev = p;
            }
        }
        let mut unreachable = initial;
        unreachable.translation.z += 3.;
        assert!(
            arm.plan_linear(&start, unreachable, &limits, IkOptions::default(), options)
                .is_err()
        );
    }
}

#[test]
#[ignore = "requires HEX_ARM_PRODUCTS and Python with PyKDL"]
fn y6_fk_and_gravity_sweep_against_pykdl() {
    compare_kdl_sweep("gp80");
}

#[test]
#[ignore = "requires HEX_ARM_PRODUCTS with GR80 and Python with PyKDL"]
fn y6_gr80_fk_and_gravity_sweep_against_pykdl() {
    compare_kdl_sweep("gr80");
}

fn compare_kdl_sweep(product: &str) {
    use hex_arm::nalgebra::Quaternion;
    use std::process::Command;

    let dir = products();
    let python = std::env::var_os("HEX_ARM_KDL_PYTHON").unwrap_or_else(|| "python3".into());
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/common/kdl_reference.py");
    let output = Command::new(python)
        .arg(script)
        .arg(&dir)
        .arg(product)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let rows = String::from_utf8(output.stdout).unwrap();
    let mut arm =
        ArmModel::new(Description::from_product_dir(dir.join("firefly_y6")).unwrap()).unwrap();
    let mut previous_opening = None;
    let mut maxima = [0.0_f64; 3];
    for row in rows.lines() {
        let v: Vec<f64> = row.split_whitespace().map(|v| v.parse().unwrap()).collect();
        assert_eq!(v.len(), 24);
        let opening = v[0];
        if previous_opening != Some(opening) {
            if opening < 0.0 {
                arm.set_tool(None);
            } else if let Some(tool) = arm.tool_mut() {
                let position = if product == "gp80" {
                    opening / 2.0
                } else {
                    opening
                };
                tool.set_positions(&[position]).unwrap();
            } else {
                let mount = Isometry3::identity();
                let tool = match product {
                    "gp80" => ToolModel::gp80(dir.join(product), mount, opening),
                    "gr80" => ToolModel::gr80(dir.join(product), mount, opening),
                    _ => unreachable!(),
                };
                arm.set_tool(Some(tool.unwrap()));
            }
            arm.set_gravity(Vector3::from_row_slice(&v[1..4])).unwrap();
            arm.set_payload(v[4] * 0.25, Point3::new(0.02, -0.01, 0.03))
                .unwrap();
            previous_opening = Some(opening);
        }
        let q = &v[5..11];
        let tcp = arm.tcp_pose(q).unwrap();
        let rotation = UnitQuaternion::new_normalize(Quaternion::new(v[17], v[14], v[15], v[16]));
        maxima[0] =
            maxima[0].max((tcp.translation.vector - Vector3::from_row_slice(&v[11..14])).norm());
        maxima[1] = maxima[1].max(tcp.rotation.angle_to(&rotation));
        for (actual, expected) in arm.gravity_effort(q).unwrap().iter().zip(&v[18..]) {
            maxima[2] = maxima[2].max((actual - expected).abs());
        }
    }
    assert_eq!(rows.lines().count(), 320);
    eprintln!(
        "{product}, 320 configurations, maximum position (m), angle (rad), gravity (Nm) errors: {maxima:?}"
    );
    assert!(
        maxima[0] < 1e-6 && maxima[1] < 1e-6 && maxima[2] < 1e-5,
        "{maxima:?}"
    );
}
