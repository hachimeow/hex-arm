use hex_arm::ArmModel;

/// Same interior Firefly posture in both legacy and rotated J3 coordinates.
pub fn configuration(model: &ArmModel) -> [f64; 6] {
    let joint = &model.joints()[2];
    let j3 = (joint.lower + joint.upper) / 2.0 - 0.37;
    [0.1, -0.5, j3, 0.1, -0.2, 0.2]
}
