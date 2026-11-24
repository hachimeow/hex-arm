use crate::description::valid_pose;
use crate::{
    ArmModel, AxisLimits, CartesianTarget, Error, IkOptions, Isometry3, JointState,
    JointTrajectory, Result, Vector3, invalid,
};
use nalgebra::UnitQuaternion;

/// TCP translation follows a line and orientation follows the shortest rotation.
/// Speeds are conservative bounds in the base frame; tolerances describe the
/// allowed deviation from that combined path.
#[derive(Debug, Clone, Copy)]
pub struct LinearOptions {
    pub translation_speed_m_s: f64,
    pub rotation_speed_rad_s: f64,
    pub position_tolerance_m: f64,
    pub orientation_tolerance_rad: f64,
    /// Maximum change of any joint between consecutive IK knots (rad or m).
    pub max_joint_step: f64,
}

impl Default for LinearOptions {
    fn default() -> Self {
        Self {
            translation_speed_m_s: 0.15,
            rotation_speed_rad_s: 0.8,
            position_tolerance_m: 0.001,
            orientation_tolerance_rad: 0.01,
            max_joint_step: 0.25,
        }
    }
}

struct Line {
    start: Isometry3<f64>,
    translation: Vector3<f64>,
    rotation: Vector3<f64>,
}

impl Line {
    fn pose(&self, u: f64) -> Isometry3<f64> {
        Isometry3::from_parts(
            (self.start.translation.vector + u * self.translation).into(),
            self.start.rotation * UnitQuaternion::from_scaled_axis(u * self.rotation),
        )
    }

    // Use the better-resolved coordinate for progress, then verify *both* errors
    // against the same pose. This also covers in-place tool rotations.
    fn progress(&self, actual: &Isometry3<f64>, options: LinearOptions) -> f64 {
        let length = self.translation.norm();
        let angle = self.rotation.norm();
        if length > 0.0
            && length / options.position_tolerance_m >= angle / options.orientation_tolerance_rad
        {
            (actual.translation.vector - self.start.translation.vector).dot(&self.translation)
                / length.powi(2)
        } else if angle > 0.0 {
            (self.start.rotation.inverse() * actual.rotation)
                .scaled_axis()
                .dot(&self.rotation)
                / angle.powi(2)
        } else {
            0.0
        }
    }

    fn contains(
        &self,
        arm: &ArmModel,
        trajectory: &JointTrajectory,
        options: LinearOptions,
        speeds: (f64, f64),
    ) -> Result<bool> {
        let ends = trajectory.section_ends();
        let mut begin = 0.0;
        let mut progress = 0.0_f64;
        let mut total_samples = 0;
        for (i, &end) in ends.iter().enumerate() {
            let span = end - begin;
            let density = (speeds.0 / options.position_tolerance_m)
                .max(speeds.1 / options.orientation_tolerance_rad);
            let count = (span * density).ceil().max(1.0);
            if !count.is_finite() || count > (200_000 - total_samples) as f64 {
                return Err(Error::Trajectory(
                    "Cartesian verification budget exceeded".into(),
                ));
            }
            let count = count as usize;
            total_samples += count;
            let dt = span / count as f64;
            let lo = i as f64 / ends.len() as f64;
            let hi = (i + 1) as f64 / ends.len() as f64;
            for sample in 0..count {
                let state = trajectory.sample(begin + (sample as f64 + 0.5) * dt)?;
                let actual = arm.tcp_pose(&state.position)?;
                progress = self.progress(&actual, options).clamp(lo.max(progress), hi);
                let expected = self.pose(progress);
                // The midpoint is a witness for this whole interval: a TCP with
                // bounded speed can travel at most half a time step from it.
                if (actual.translation.vector - expected.translation.vector).norm()
                    + 0.5 * dt * speeds.0
                    > options.position_tolerance_m
                    || actual.rotation.angle_to(&expected.rotation) + 0.5 * dt * speeds.1
                        > options.orientation_tolerance_rad
                {
                    return Ok(false);
                }
            }
            begin = end;
        }
        let last = arm.tcp_pose(&trajectory.sample(begin)?.position)?;
        let goal = self.pose(1.0);
        Ok((last.translation.vector - goal.translation.vector).norm()
            <= options.position_tolerance_m
            && last.rotation.angle_to(&goal.rotation) <= options.orientation_tolerance_rad)
    }
}

impl ArmModel {
    /// Cartesian LIN in the base frame. All IK, retiming and path checks finish
    /// before a trajectory is returned. A moving start must fit the speed budget.
    pub fn plan_linear(
        &self,
        start: &JointState,
        target: Isometry3<f64>,
        limits: &[AxisLimits],
        ik: IkOptions,
        options: LinearOptions,
    ) -> Result<JointTrajectory> {
        start.validate(self.dof())?;
        if !valid_pose(&target)
            || limits.len() != self.dof()
            || ![
                options.translation_speed_m_s,
                options.rotation_speed_rad_s,
                options.position_tolerance_m,
                options.orientation_tolerance_rad,
                options.max_joint_step,
            ]
            .iter()
            .all(|v| v.is_finite() && *v > 0.)
        {
            return Err(invalid(
                "invalid Cartesian line target, axis count or limits",
            ));
        }
        let origin = self.tcp_pose(&start.position)?;
        let line = Line {
            start: origin,
            translation: target.translation.vector - origin.translation.vector,
            rotation: (origin.rotation.inverse() * target.rotation).scaled_axis(),
        };
        let (limits, speeds) = self.linear_speed_limits(limits, options)?;
        let mut sections = (line.translation.norm() / 0.01)
            .max(line.rotation.norm() / 0.05)
            .ceil()
            .max(1.) as usize;
        const MAX_SECTIONS: usize = 256;
        while sections <= MAX_SECTIONS {
            let mut knots = Vec::with_capacity(sections);
            for i in 1..=sections {
                let seed = knots.last().unwrap_or(&start.position);
                let pose = line.pose(i as f64 / sections as f64);
                let next = self.inverse(CartesianTarget::Pose(pose), seed, ik)?;
                if next
                    .iter()
                    .zip(seed)
                    .any(|(a, b)| (a - b).abs() > options.max_joint_step)
                {
                    break;
                }
                knots.push(next);
            }
            if knots.len() == sections {
                let goal = knots.pop().expect("at least one section");
                let trajectory = self.plan_through(start, &goal, knots, &limits, true)?;
                if trajectory.joint_steps_within(options.max_joint_step)
                    && line.contains(self, &trajectory, options, speeds)?
                {
                    return Ok(trajectory);
                }
            }
            sections *= 2;
        }
        Err(Error::Trajectory(
            "Cartesian line exceeds path tolerance, joint step or subdivision limit".into(),
        ))
    }

    fn linear_speed_limits(
        &self,
        limits: &[AxisLimits],
        options: LinearOptions,
    ) -> Result<(Vec<AxisLimits>, (f64, f64))> {
        // A rotary joint's TCP speed is at most |qdot| times its downstream
        // reach. Summing the contributions bounds every TCP pose between knots.
        let mut limits = limits.to_vec();
        let mut reach = self.flange_to_tcp().translation.vector.norm();
        let (mut linear, mut angular) = (0.0, 0.0);
        let mut i = self.tree.tip;
        while i != 0 {
            let link = &self.tree.links[i];
            if let Some(e) = &link.edge {
                let j = &self.joints()[e.drive.index];
                let v = &mut limits[e.drive.index].velocity;
                if !v.is_finite() || *v <= 0.0 {
                    return Err(invalid(
                        "linear planning requires finite positive joint speeds",
                    ));
                }
                *v = v.min(j.velocity);
                if e.linear {
                    linear += *v;
                    reach += j.lower.abs().max(j.upper.abs());
                } else {
                    linear += reach * *v;
                    angular += *v;
                }
            }
            reach += link.origin.translation.vector.norm();
            i = link.parent;
        }
        let ratio = (linear / options.translation_speed_m_s)
            .max(angular / options.rotation_speed_rad_s)
            .max(1.0);
        if !ratio.is_finite() {
            return Err(invalid("unbounded tool reach or Cartesian velocity"));
        }
        for l in &mut limits {
            l.velocity /= ratio;
        }
        Ok((limits, (linear / ratio, angular / ratio)))
    }
}
