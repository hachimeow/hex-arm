//! Adapter for the all-rotary serial chain supported by hex-arm-dynamics.
use crate::description::{Tree, valid_pose};
use crate::{Isometry3, Result, Vector3, invalid, values};
use hex_arm_dynamics::ArmDynamics;
use nalgebra::{Matrix3, Rotation3, Translation3, UnitQuaternion};
use std::{fmt, sync::OnceLock};

#[derive(Clone)]
pub(crate) struct SerialDynamics {
    bare: ArmDynamics,
    loaded: OnceLock<ArmDynamics>,
}

impl fmt::Debug for SerialDynamics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SerialDynamics")
            .field("dof", &self.bare.dof())
            .finish_non_exhaustive()
    }
}

impl SerialDynamics {
    /// Build from the validated tree so both solvers see the same normalized axes
    /// and product joint order. Other topologies use the general tree model.
    pub fn from_tree(tree: &Tree) -> Option<Self> {
        if tree.tip != tree.drivers.len() || tree.links.len() != tree.tip + 1 {
            return None;
        }
        let mut joints = Vec::with_capacity(tree.tip);
        let mut links = Vec::with_capacity(tree.tip);
        for (i, link) in tree.links[1..].iter().enumerate() {
            let edge = link.edge.as_ref()?;
            if link.parent != i || edge.linear || edge.mimic || edge.drive.index != i {
                return None;
            }
            let r = link.origin.rotation.to_rotation_matrix();
            let rot = std::array::from_fn(|row| std::array::from_fn(|col| r[(row, col)] as f32));
            let xyz = link.origin.translation.vector.cast::<f32>();
            let com = link.com.coords.cast::<f32>();
            let mass = link.mass as f32;
            if !xyz.iter().chain(com.iter()).all(|x| x.is_finite()) || !mass.is_finite() {
                return None;
            }
            joints.push((xyz.into(), rot, edge.axis.as_ref().cast::<f32>().into()));
            links.push((mass, com.into()));
        }
        Some(Self {
            bare: ArmDynamics::from_parts(joints, links, [0., 0., -9.80665]),
            loaded: OnceLock::new(),
        })
    }

    pub fn clear_load(&mut self) {
        self.loaded.take();
    }

    fn coordinates(&self, q: &[f64]) -> Result<Vec<f32>> {
        values("joint coordinates", q, self.bare.dof())?;
        let q: Vec<_> = q.iter().map(|&v| v as f32).collect();
        if !q.iter().all(|v| v.is_finite()) {
            return Err(invalid("joint coordinates exceed dynamics precision"));
        }
        Ok(q)
    }

    pub fn flange_pose(&self, q: &[f64]) -> Result<Isometry3<f64>> {
        let q = self.coordinates(q)?;
        let poses = self.bare.link_poses(&q);
        let tip = poses.last().ok_or_else(|| invalid("empty serial chain"))?;
        let r = Matrix3::from_fn(|row, col| f64::from(tip.rot[row][col]));
        let rotation = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r));
        let pose = Isometry3::from_parts(
            Translation3::from(tip.pos.map(f64::from)),
            UnitQuaternion::new_normalize(rotation.into_inner()),
        );
        if !valid_pose(&pose) {
            return Err(invalid("non-finite dynamics flange pose"));
        }
        Ok(pose)
    }

    pub fn gravity_effort(
        &self,
        q: &[f64],
        gravity: Vector3<f64>,
        mass: f64,
        moment: Vector3<f64>,
    ) -> Result<Vec<f64>> {
        let q = self.coordinates(q)?;
        let gravity = gravity.cast::<f32>();
        let model = if mass > 0.0 {
            let com = (moment / mass).cast::<f32>();
            let mass = mass as f32;
            if !mass.is_finite() || !com.iter().all(|v| v.is_finite()) {
                return Err(invalid("tool load exceeds dynamics precision"));
            }
            self.loaded
                .get_or_init(|| self.bare.with_tip_payload(mass, com.into()))
        } else {
            &self.bare
        };
        let effort = model.gravity_torque_with(&q, gravity.into());
        if !effort.iter().all(|v| v.is_finite()) {
            return Err(invalid("non-finite dynamics gravity effort"));
        }
        Ok(effort.into_iter().map(f64::from).collect())
    }
}
