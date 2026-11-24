//! Configure Firefly PDOs and verify Disabled feedback. This entry point only
//! initializes communication. Arguments: SocketCAN interface, optional gripper node ID.
#[cfg(target_os = "linux")]
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    use can_transport::socketcan::SocketCanBus;
    use hex_arm::hardware::{ArmBus, BusConfig, MeowMotorLogic};
    use hex_motor::canopen::sdo;
    use std::{
        sync::Arc,
        time::{Duration, Instant},
    };
    let mut args = std::env::args().skip(1);
    let iface = args
        .next()
        .ok_or("usage: commission <can-interface> [tool-node, e.g. 0x0f]")?;
    let tool = args
        .next()
        .map(|s| match s.strip_prefix("0x") {
            Some(hex) => u8::from_str_radix(hex, 16),
            None => s.parse::<u8>(),
        })
        .transpose()?;
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    let bus = Arc::new(SocketCanBus::open(&iface)?);
    let config = BusConfig::firefly_y6(tool);
    let mut expected = config.arm_nodes.clone();
    expected.extend(tool);
    let mut arm = ArmBus::new(bus.clone(), config)?;
    let now = Instant::now();
    arm.initialize().await?;
    println!(
        "Batch identification and PDO initialization: {:.3} s",
        now.elapsed().as_secs_f64()
    );
    let timeout = Some(Duration::from_millis(250));
    for id in expected {
        let tpdo1 = sdo::upload_u16(bus.as_ref(), id, 0x1800, 5, timeout).await?;
        let tpdo2 = sdo::upload_u16(bus.as_ref(), id, 0x1801, 5, timeout).await?;
        let rpdo1 = sdo::upload_u32(bus.as_ref(), id, 0x1400, 1, timeout).await?;
        let rpdo2 = sdo::upload_u32(bus.as_ref(), id, 0x1401, 1, timeout).await?;
        let s = arm.node_status(id)?;
        let m = &s.measurements;
        if s.logic != Some(MeowMotorLogic::Disabled)
            || m.detailed_error != Some(0)
            || m.tpdo1_generation == 0
            || m.tpdo2_generation == 0
        {
            return Err(format!("node 0x{id:02x}: unexpected feedback {:?}", s.logic).into());
        }
        let info = arm
            .inventory()
            .into_iter()
            .find(|n| n.node_id == id)
            .ok_or("missing identity")?;
        println!(
            "0x{id:02X} {} {:?} {:?} error=0 TPDO={tpdo1}/{tpdo2} ms frames={}/{} RPDO={:#05X}/{:#05X} encoder={:.7} rev",
            info.friendly_name(),
            s.connection.nmt_state,
            s.logic,
            m.tpdo1_generation,
            m.tpdo2_generation,
            rpdo1 & 0x7ff,
            rpdo2 & 0x7ff,
            m.position.ok_or("missing position")?.to_revolutions()
        );
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("This commissioning example requires Linux SocketCAN.");
}
