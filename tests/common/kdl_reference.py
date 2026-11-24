"""Independent FK and gravity samples for the Firefly Y6 with a GP80 or GR80."""
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import PyKDL as kdl


def vector(xyz):
    return kdl.Vector(*map(float, xyz.split()))


def transform(origin):
    if origin is None:
        return kdl.Frame()
    rotation = kdl.Rotation.RPY(*map(float, origin.get("rpy", "0 0 0").split()))
    return kdl.Frame(rotation, vector(origin.get("xyz", "0 0 0")))


def inertia(link):
    inertial = link.find("inertial")
    if inertial is None:
        return kdl.RigidBodyInertia()
    mass = float(inertial.find("mass").get("value"))
    com = transform(inertial.find("origin")).p
    # Rotational inertia does not contribute to the static gravity term.
    return kdl.RigidBodyInertia(mass, com, kdl.RotationalInertia())


def segment(joint, links):
    name = joint.find("child").get("link")
    origin = transform(joint.find("origin"))
    if joint.get("type") == "fixed":
        motion = kdl.Joint(kdl.Joint.Fixed)
    else:
        axis = origin.M * vector(joint.find("axis").get("xyz"))
        kind = kdl.Joint.TransAxis if joint.get("type") == "prismatic" else kdl.Joint.RotAxis
        motion = kdl.Joint(joint.get("name"), origin.p, axis, kind)
    return kdl.Segment(name, motion, origin, inertia(links[name]))


def links(robot):
    return {link.get("name"): link for link in robot.findall("link")}


def reference_chain(arm, gripper, position, loaded):
    chain = kdl.Chain()
    arm_links = links(arm)
    for joint in arm.findall("joint"):
        chain.addSegment(segment(joint, arm_links))
    if position < 0:
        return chain

    tool_links = links(gripper)
    frames = {"base_link": kdl.Frame()}
    driver, = [j.get("name") for j in gripper.findall("joint")
               if j.get("type") != "fixed" and j.find("mimic") is None]
    for joint in gripper.findall("joint"):
        q = position
        mimic = joint.find("mimic")
        if mimic is not None:
            assert mimic.get("joint") == driver
            q = q * float(mimic.get("multiplier", 1)) + float(mimic.get("offset", 0))
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        frames[child] = frames[parent] * segment(joint, tool_links).pose(q)
    # Visit each fixed tool mass in its actual pose, then return to the flange.
    fixed = kdl.Joint(kdl.Joint.Fixed)
    for name, frame in frames.items():
        chain.addSegment(kdl.Segment(name, fixed, frame, inertia(tool_links[name])))
        chain.addSegment(kdl.Segment(fixed, frame.Inverse()))
    payload = kdl.RigidBodyInertia(0.25 if loaded else 0, kdl.Vector(0.02, -0.01, 0.03),
                                   kdl.RotationalInertia())
    chain.addSegment(kdl.Segment("active_tcp", fixed, frames["tcp"], payload))
    return chain


def main(products, model):
    arm = ET.parse(products / "firefly_y6/urdf/xpkg_urdf_firefly_y6.urdf").getroot()
    gripper = ET.parse(products / model / "urdf" / f"{model}.urdf").getroot()
    bounds = [(float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
              for j in arm.findall("joint")]
    standard = [0, 0, -9.80665]
    tilted = [1.4, -2, -9.4]
    middle, opened = {"gp80": (0.038, 0.0765), "gr80": (0.3, 0.6)}[model]
    for opening, gravity, loaded in [(-1, standard, False), (0, standard, False),
                                     (middle, tilted, False), (opened, tilted, True),
                                     (-1, standard, False)]:
        position = opening / 2 if model == "gp80" else opening
        chain = reference_chain(arm, gripper, position, loaded)
        fk = kdl.ChainFkSolverPos_recursive(chain)
        dynamics = kdl.ChainDynParam(chain, kdl.Vector(*gravity))
        for sample in range(64):
            q, torque = kdl.JntArray(len(bounds)), kdl.JntArray(len(bounds))
            for i, (lower, upper) in enumerate(bounds):
                fraction = 0.5 + 0.499 * math.sin(sample * 1.3731 + (i + 1) * 2.394)
                q[i] = lower + fraction * (upper - lower) if sample else 0.0
            tcp = kdl.Frame()
            assert fk.JntToCart(q, tcp) == 0
            assert dynamics.JntToGravity(q, torque) == 0
            print(opening, *gravity, int(loaded), *q, *tcp.p, *tcp.M.GetQuaternion(), *torque)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "gp80")
