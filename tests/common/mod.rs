use hex_arm::{ArmModel, Description};

pub const ARM: &str = r#"<robot name="two_axis">
<link name="base_link"/>
<link name="upper"><inertial><origin xyz="0.5 0 0"/><mass value="2"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial></link>
<link name="lower"><inertial><origin xyz="0.4 0 0"/><mass value="1"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial></link>
<link name="flange"><inertial><origin xyz="0.1 0 0"/><mass value="0.1"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial></link>
<link name="side"><inertial><origin xyz="0.05 0 0"/><mass value="0.4"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial></link>
<joint name="elbow" type="revolute"><parent link="upper"/><child link="lower"/><origin xyz="1 0 0"/><axis xyz="0 1 0"/><limit lower="0" upper="2.8" effort="8" velocity="1"/></joint>
<joint name="tip_joint" type="fixed"><parent link="lower"/><child link="flange"/><origin xyz="0.8 0 0"/></joint>
<joint name="shoulder" type="revolute"><parent link="base_link"/><child link="upper"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" effort="8" velocity="1.5"/></joint>
<joint name="side_joint" type="fixed"><parent link="upper"/><child link="side"/><origin xyz="0.25 0 0"/></joint>
</robot>"#;

pub fn arm() -> ArmModel {
    ArmModel::new(Description::from_urdf(ARM, "base_link", "flange").unwrap()).unwrap()
}

/// Same interior Firefly posture in both legacy and rotated J3 coordinates.
pub fn firefly_configuration(model: &ArmModel) -> [f64; 6] {
    let joint = &model.joints()[2];
    let j3 = (joint.lower + joint.upper) / 2.0 - 0.37;
    [0.1, -0.5, j3, 0.1, -0.2, 0.2]
}
