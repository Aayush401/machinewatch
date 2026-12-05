const DEMO_MACHINES = ['DEMO-001', 'DEMO-002', 'DEMO-003', 'DEMO-004', 'DEMO-005', ''] as const
const MACHINE_TYPES = ['L', 'M', 'H'] as const

/**
 * Generate 200 clearly synthetic browser-side CSV rows within RunInput bounds.
 * Timestamps are intentionally omitted because the backend stamps server created_at.
 */
export function buildBrowserDemoCsv(rowCount = 200): string {
  const header =
    'type,air_temperature_k,process_temperature_k,rotational_speed_rpm,torque_nm,tool_wear_min,machine,run_label'
  const lines = [header]

  for (let i = 0; i < rowCount; i += 1) {
    const machineType = MACHINE_TYPES[i % MACHINE_TYPES.length]
    const machine = DEMO_MACHINES[i % DEMO_MACHINES.length]
    const stressCycle = i % 7

    const airTemp = Number((297.2 + (i % 9) * 0.7).toFixed(1))
    const tempGap = stressCycle === 0 ? 8.2 : 9.4 + (i % 5) * 0.4
    const processTemp = Number((airTemp + tempGap).toFixed(1))

    let rpm = 1520 + ((i * 37) % 420)
    let torque = 32 + ((i * 11) % 24)
    let wear = 20 + ((i * 17) % 165)

    // Inject periodic high-stress synthetic profiles so alerts, medium bands, and histograms populate cleanly.
    if (stressCycle === 1) {
      rpm = 1240 + (i % 90)
      torque = 62 + (i % 14)
      wear = 195 + (i % 45)
    } else if (stressCycle === 2) {
      rpm = 2480 + (i % 260)
      torque = 18 + (i % 8)
      wear = 140 + (i % 70)
    } else if (stressCycle === 3) {
      rpm = 1340 + (i % 110)
      torque = 51 + (i % 12)
      wear = 155 + (i % 55)
    }

    const label = `browser_demo_${String(i + 1).padStart(3, '0')}`
    lines.push(
      `${machineType},${airTemp},${processTemp},${rpm},${torque.toFixed(1)},${wear},${machine},${label}`,
    )
  }

  return `${lines.join('\n')}\n`
}
