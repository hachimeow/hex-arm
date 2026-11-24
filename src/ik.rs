use crate::description::valid_pose;
use crate::{ArmModel, Error, Result, invalid, values};
use nalgebra::{DMatrix, DVector, Isometry3, Point3, Vector3};

/// Both goals refer to the currently installed TCP, expressed in arm base coordinates.
#[derive(Debug, Clone, Copy)]
pub enum CartesianTarget {
    /// XYZ only, leaving orientation free.
    Position(Point3<f64>),
    /// XYZ and orientation.
    Pose(Isometry3<f64>),
}

#[derive(Debug, Clone, Copy)]
pub struct IkOptions {
    pub position_tolerance_m: f64,
    pub orientation_tolerance_rad: f64,
    /// Length used to weight one radian in the least-squares objective.
    pub orientation_weight_m: f64,
    pub max_iterations: usize,
    pub max_step: f64,
    pub initial_damping: f64,
}

impl Default for IkOptions {
    fn default() -> Self {
        Self {
            position_tolerance_m: 1e-5,
            orientation_tolerance_rad: 1e-4,
            orientation_weight_m: 0.2,
            max_iterations: 180,
            max_step: 0.22,
            initial_damping: 0.005,
        }
    }
}

impl CartesianTarget {
    fn error(self, actual: Isometry3<f64>, weight: f64) -> (DVector<f64>, f64, f64) {
        let (xyz, omega) = match self {
            Self::Position(p) => (p.coords, None),
            Self::Pose(t) => (
                t.translation.vector,
                Some((t.rotation * actual.rotation.inverse()).scaled_axis()),
            ),
        };
        let dp = xyz - actual.translation.vector;
        let mut error = DVector::zeros(if omega.is_some() { 6 } else { 3 });
        error.fixed_rows_mut::<3>(0).copy_from(&dp);
        if let Some(w) = omega {
            error.fixed_rows_mut::<3>(3).copy_from(&(w * weight));
        }
        (
            error,
            dp.norm(),
            omega.unwrap_or_else(Vector3::zeros).norm(),
        )
    }
}

impl ArmModel {
    /// Seeded, bounded damped least-squares IK with adaptive damping and line search.
    pub fn inverse(
        &self,
        target: CartesianTarget,
        seed: &[f64],
        options: IkOptions,
    ) -> Result<Vec<f64>> {
        values("IK seed", seed, self.dof())?;
        let valid = match target {
            CartesianTarget::Position(p) => p.coords.iter().all(|x| x.is_finite()),
            CartesianTarget::Pose(t) => valid_pose(&t),
        };
        if !valid
            || options.max_iterations == 0
            || ![
                options.max_step,
                options.initial_damping,
                options.position_tolerance_m,
                options.orientation_tolerance_rad,
                options.orientation_weight_m,
            ]
            .iter()
            .all(|x| x.is_finite() && *x > 0.)
        {
            return Err(invalid("invalid IK target or solver parameters"));
        }
        let bounded: Vec<_> = seed
            .iter()
            .zip(self.joints())
            .map(|(v, j)| v.clamp(j.lower, j.upper))
            .collect();
        let flange_to_tcp = self.flange_to_tcp();
        let mut best_cost = f64::INFINITY;
        let mut best_q = bounded.clone();
        // Try the measured branch first. A deterministic interior seed can leave
        // a singular fully extended or folded starting configuration.
        // Bounded restarts explore other joint-limit basins after the local seeds
        // fail, following TRAC-IK's restart strategy. Fixed seed makes replay deterministic.
        let mut restarts = fastrand::Rng::with_seed(17);
        for attempt in 0..7 {
            let mut q = bounded.clone();
            if attempt >= 3 {
                for (v, j) in q.iter_mut().zip(self.joints()) {
                    let span = std::f64::consts::PI;
                    let lo = if j.lower.is_finite() {
                        j.lower
                    } else {
                        *v - span
                    };
                    let hi = if j.upper.is_finite() {
                        j.upper
                    } else {
                        *v + span
                    };
                    let t = restarts.f64();
                    *v = (1.0 - t) * lo + t * hi;
                }
            } else if attempt > 0 {
                for (i, (v, j)) in q.iter_mut().zip(self.joints()).enumerate() {
                    let sign = if (i + attempt) % 2 == 0 { 1.0 } else { -1.0 };
                    let center = if j.lower.is_finite() && j.upper.is_finite() {
                        0.5 * (j.lower + j.upper)
                    } else {
                        *v
                    };
                    *v = (0.5 * (*v + center) + sign * options.max_step).clamp(j.lower, j.upper);
                }
            }
            let mut damping = options.initial_damping;
            for _ in 0..options.max_iterations {
                let frames = self.tree.frames(&q, false)?;
                let tcp = frames[self.tree.tip] * flange_to_tcp;
                let (error, pos, angle) = target.error(tcp, options.orientation_weight_m);
                if pos <= options.position_tolerance_m && angle <= options.orientation_tolerance_rad
                {
                    // Verify the externally visible pose as well: serial FK is f32.
                    let (_, actual_pos, actual_angle) =
                        target.error(self.tcp_pose(&q)?, options.orientation_weight_m);
                    if actual_pos <= options.position_tolerance_m
                        && actual_angle <= options.orientation_tolerance_rad
                    {
                        return Ok(q);
                    }
                }
                let cost = error.norm_squared();
                if cost < best_cost {
                    best_cost = cost;
                    best_q.clone_from(&q);
                }
                let mut jac = self
                    .jacobian_at(&frames, tcp.translation.vector)
                    .rows(0, error.len())
                    .into_owned();
                if error.len() == 6 {
                    jac.rows_mut(3, 3).scale_mut(options.orientation_weight_m);
                }
                let mut delta = damped_step(&jac, &error, damping)?;
                // Release the degrees of freedom that can still reduce the residual.
                // A joint at a bound cannot contribute an outward velocity.
                let mut limited = false;
                for (i, j) in self.joints().iter().enumerate() {
                    if (q[i] <= j.lower + 1e-10 && delta[i] < 0.)
                        || (q[i] >= j.upper - 1e-10 && delta[i] > 0.)
                    {
                        jac.column_mut(i).fill(0.);
                        limited = true;
                    }
                }
                if limited {
                    delta = damped_step(&jac, &error, damping)?;
                }
                delta /= (delta.amax() / options.max_step).max(1.);
                let mut scale = 1.0;
                let mut improved = false;
                for _ in 0..8 {
                    let candidate: Vec<_> = self
                        .joints()
                        .iter()
                        .enumerate()
                        .map(|(i, j)| (q[i] + scale * delta[i]).clamp(j.lower, j.upper))
                        .collect();
                    let frames = self.tree.frames(&candidate, false)?;
                    let (next, _, _) = target.error(
                        frames[self.tree.tip] * flange_to_tcp,
                        options.orientation_weight_m,
                    );
                    if next.norm_squared() < cost {
                        q = candidate;
                        improved = true;
                        break;
                    }
                    scale *= 0.5;
                }
                if improved {
                    damping = (damping * 0.65).max(1e-6);
                } else {
                    damping *= 4.0;
                    if damping > 5.0 {
                        break;
                    }
                }
            }
        }
        let (_, position_m, angle_rad) =
            target.error(self.tcp_pose(&best_q)?, options.orientation_weight_m);
        Err(Error::Ik {
            position_m,
            angle_rad,
        })
    }
}

fn damped_step(j: &DMatrix<f64>, e: &DVector<f64>, damping: f64) -> Result<DVector<f64>> {
    let mut a = j * j.transpose();
    for i in 0..a.nrows() {
        a[(i, i)] += damping * damping;
    }
    let factor = a
        .cholesky()
        .ok_or_else(|| invalid("non-finite or singular IK system"))?;
    Ok(j.transpose() * factor.solve(e))
}
