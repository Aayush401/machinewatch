import type { SimulatePayload } from '../types/api'

export interface SimulatorPreset {
  id: string
  label: string
  description: string
  values: SimulatePayload
}

// Selected strictly from real rows in data/processed/train.csv (UDI 1–6000);
// val.csv and test.csv were never read for preset selection.
export const SIMULATOR_PRESETS: SimulatorPreset[] = [
  {
    id: 'typical',
    label: 'Typical run',
    description: 'Median-like non-failure run from train.csv',
    values: {
      type: 'L',
      air_temperature_k: 300.1,
      process_temperature_k: 309.8,
      rotational_speed_rpm: 1532,
      torque_nm: 39.8,
      tool_wear_min: 115,
    },
  },
  {
    id: 'overstrain',
    label: 'Overstrain (OSF)',
    description: 'High torque x tool wear from train.csv',
    values: {
      type: 'L',
      air_temperature_k: 298.4,
      process_temperature_k: 308.2,
      rotational_speed_rpm: 1282,
      torque_nm: 60.7,
      tool_wear_min: 216,
    },
  },
  {
    id: 'power',
    label: 'Power (PWF)',
    description: 'Excess mechanical power (> 9,000 W) from train.csv',
    values: {
      type: 'L',
      air_temperature_k: 298.4,
      process_temperature_k: 308.3,
      rotational_speed_rpm: 1433,
      torque_nm: 62.3,
      tool_wear_min: 20,
    },
  },
  {
    id: 'heat',
    label: 'Heat dissipation (HDF)',
    description: 'Narrow temp difference (< 8.6 K) and low rpm from train.csv',
    values: {
      type: 'M',
      air_temperature_k: 300.8,
      process_temperature_k: 309.4,
      rotational_speed_rpm: 1342,
      torque_nm: 62.4,
      tool_wear_min: 113,
    },
  },
  {
    id: 'tool-wear',
    label: 'Tool wear (TWF)',
    description: 'High wear with normal power/temp from train.csv',
    values: {
      type: 'L',
      air_temperature_k: 298.8,
      process_temperature_k: 308.9,
      rotational_speed_rpm: 1455,
      torque_nm: 41.3,
      tool_wear_min: 208,
    },
  },
]
