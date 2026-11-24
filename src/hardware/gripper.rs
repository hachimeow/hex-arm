use super::{MeowMotorLogic, Servo, ToolEncoder, node_error};
use crate::{JointSpec, Result, invalid};
use hex_motor::meow_motor::{MeowMotorMode, MeowMotorTarget, MeowProfileLimits, SignedQ8_24};
use std::time::Duration;

/// Full jaw opening, measured between the two fingers.
#[derive(Debug, Clone, Copy)]
pub enum GripperTarget {
    Open,
    Closed,
    Width(f64),
}

/// Width units refer to the motion of both fingers together. Torque is the
/// drive's maximum torque in permille, read back before sending the position.
#[derive(Debug, Clone, Copy)]
pub struct GripperLimits {
    pub width_speed_m_s: f64,
    pub width_acceleration_m_s2: f64,
    pub max_torque_permille: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct GripperState {
    pub width_m: f64,
    pub width_velocity_m_s: Option<f64>,
    pub torque_permille: Option<i16>,
    pub mode: MeowMotorLogic,
}

impl ToolEncoder {
    pub(super) fn gp80_position(
        self,
        position: SignedQ8_24,
        joint: &JointSpec,
        node: u8,
    ) -> Result<f64> {
        let q = self
            .units_per_rev
            .mul_add(position.to_revolutions(), self.offset);
        // One encoder count at an endpoint can round to the other side of the limit.
        let count = self.units_per_rev.abs() / (1_u32 << SignedQ8_24::FRACTIONAL_BITS) as f64;
        if !q.is_finite() || q < joint.lower - count || q > joint.upper + count {
            return Err(node_error(
                node,
                "gripper encoder outside the calibrated stroke",
            ));
        }
        Ok(q.clamp(joint.lower, joint.upper))
    }
}

impl Servo<'_> {
    fn gp80_drive(&self) -> Result<(u8, ToolEncoder, &JointSpec)> {
        let joint = self
            .model()
            .tool()
            .ok_or_else(|| invalid("no gripper mounted"))?
            .gp80_joint()?;
        let node = self
            .hardware
            .config
            .tool
            .ok_or_else(|| invalid("no gripper node configured"))?;
        let encoder = node
            .encoder
            .filter(|e| e.joint_index == 0)
            .ok_or_else(|| invalid("GP80 requires a calibrated finger_joint1 encoder"))?;
        Ok((node.node_id, encoder, joint))
    }

    /// Read current opening directly from the calibrated motor feedback.
    pub fn gripper_state(&self) -> Result<GripperState> {
        let (node, encoder, joint) = self.gp80_drive()?;
        let state = self
            .hardware
            .checked_state(self.hardware.config.arm_nodes.len(), node)?;
        let mode = state
            .logic
            .ok_or_else(|| node_error(node, "missing gripper mode"))?;
        if matches!(mode, MeowMotorLogic::Error { .. }) {
            return Err(node_error(node, format!("gripper fault: {mode:?}")));
        }
        let position = state
            .measurements
            .position
            .ok_or_else(|| node_error(node, "missing gripper position"))?;
        let q = encoder.gp80_position(position, joint, node)?;
        Ok(GripperState {
            width_m: 2.0 * q,
            width_velocity_m_s: state
                .measurements
                .velocity_rev_per_s
                .map(|v| 2.0 * encoder.units_per_rev * v),
            torque_permille: state.measurements.torque_permille,
            mode,
        })
    }

    /// Issue a profile-position command with a verified motor torque ceiling.
    /// Returns the accepted target width. The arm continues ticking during SDO
    /// writes and mode confirmation; the tool drive executes its own profile.
    pub async fn command_gripper(
        &mut self,
        target: GripperTarget,
        limits: GripperLimits,
        arm_period: Duration,
    ) -> Result<f64> {
        let (id, encoder, joint) = self.gp80_drive()?;
        let q = match target {
            GripperTarget::Open => joint.upper,
            GripperTarget::Closed => joint.lower,
            GripperTarget::Width(width) => width / 2.0,
        };
        joint.check_position(q)?;
        if !limits.width_speed_m_s.is_finite()
            || limits.width_speed_m_s <= 0.
            || !limits.width_acceleration_m_s2.is_finite()
            || limits.width_acceleration_m_s2 <= 0.
            || limits.max_torque_permille > 1000
        {
            return Err(invalid("invalid gripper profile or motor torque limit"));
        }
        let scale = encoder.units_per_rev.abs();
        let profile = MeowProfileLimits {
            velocity_rev_per_s: ((limits.width_speed_m_s / 2.0).min(joint.velocity) / scale) as f32,
            acceleration_rev_per_s2: ((limits.width_acceleration_m_s2 / 2.0)
                .min(joint.acceleration)
                / scale) as f32,
            deceleration_rev_per_s2: ((limits.width_acceleration_m_s2 / 2.0)
                .min(joint.deceleration)
                / scale) as f32,
        };
        profile.validate().map_err(|e| invalid(e.to_string()))?;
        let position = SignedQ8_24::from_revolutions((q - encoder.offset) / encoder.units_per_rev)
            .map_err(|e| invalid(e.to_string()))?;
        let mode = self.gripper_state()?.mode;
        let pp = MeowMotorLogic::Enabled(MeowMotorMode::ProfilePosition);
        if mode != MeowMotorLogic::Disabled && mode != pp {
            return Err(node_error(
                id,
                "gripper must be Disabled or in Profile Position",
            ));
        }
        if arm_period.is_zero() {
            return Err(invalid("servo period must be positive"));
        }
        self.tick().await?;
        let manager = self.hardware.manager.clone();
        self.service_while(arm_period, async move {
            manager
                .set_max_torque(id, limits.max_torque_permille)
                .await?;
            manager.set_profile_limits(id, profile).await?;
            let target = MeowMotorTarget::ProfilePosition { position };
            if mode == pp {
                manager.set_target_sdo(id, target).await?;
            } else {
                manager.set_mode_sdo(id, target).await?;
            }
            Ok(())
        })
        .await?;
        Ok(2.0 * q)
    }

    /// Wait for measured opening and speed. Contact may prevent a commanded
    /// close from reaching its endpoint; torque and measured width remain readable.
    pub async fn wait_gripper(
        &mut self,
        width_m: f64,
        tolerance_m: f64,
        speed_tolerance_m_s: f64,
        arm_period: Duration,
        timeout: Duration,
    ) -> Result<GripperState> {
        self.gp80_drive()?.2.check_position(width_m / 2.0)?;
        if ![tolerance_m, speed_tolerance_m_s]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
            || arm_period.is_zero()
            || timeout.is_zero()
        {
            return Err(invalid("invalid gripper wait tolerances or timing"));
        }
        let wait = async {
            let mut timer = tokio::time::interval(arm_period);
            timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                timer.tick().await;
                self.tick().await?;
                let state = self.gripper_state()?;
                if state.mode != MeowMotorLogic::Enabled(MeowMotorMode::ProfilePosition) {
                    return Err(invalid("gripper left Profile Position while waiting"));
                }
                if (state.width_m - width_m).abs() <= tolerance_m
                    && state
                        .width_velocity_m_s
                        .is_some_and(|v| v.abs() <= speed_tolerance_m_s)
                {
                    return Ok(state);
                }
            }
        };
        tokio::time::timeout(timeout, wait)
            .await
            .map_err(|_| crate::Error::GripperTimeout { width_m, timeout })?
    }

    /// Release the tool drive independently before detaching it.
    pub async fn disable_gripper(&mut self, arm_period: Duration) -> Result<()> {
        let (id, _, _) = self.gp80_drive()?;
        let manager = self.hardware.manager.clone();
        self.service_while(arm_period, async move {
            manager.disable(id).await?;
            Ok(())
        })
        .await
    }
}
