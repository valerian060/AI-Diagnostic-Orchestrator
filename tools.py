
from typing import List,Dict,Any
def yolo_search(domain : str,img_link: str) -> List[Dict[str,Any]]:
    
    detected = [
    {
        "name": "sediment_filter",
        "confidence": 0.94,
        "box": {"x_min": 45.2, "y_min": 210.0, "x_max": 125.5, "y_max": 540.0}
    },
    {
        "name": "ro_membrane",
        "confidence": 0.89,
        "box": {"x_min": 180.0, "y_min": 65.5, "x_max": 490.2, "y_max": 140.0}
    },
    {
        "name": "carbon_filter",
        "confidence": 0.91,
        "box": {"x_min": 130.1, "y_min": 210.0, "x_max": 215.8, "y_max": 540.0}
    },
    {
        "name": "auto_shutoff_valve",
        "confidence": 0.78,
        "box": {"x_min": 320.6, "y_min": 165.0, "x_max": 375.1, "y_max": 215.0}
    }
]
    return detected

def query_db(domain : str,db_query : str):
    return f"""
    "### Stage 1 & 2 Pre-Filter Maintenance Matrix
- **Symptoms:** Drop in overall system line pressure, slow tank replenishment, audible pump vibrating.
- **Root Cause:** High sediment density or organic particulate loading in the 5-micron sediment block.
- **Corrective Protocol:** Depressurize the filter housing array, extract the sediment cartridge, and verify physical core discoloration. Ensure feed line pressure sits above 40 PSI before checking downstream components.

---

### RO Membrane Technical Specifications & Troubleshooting
- **Symptoms:** High Total Dissolved Solids (TDS) in output water, low pure water flow rate, high waste-line rejection ratio.
- **Root Cause:** Calcium carbonate scaling or organic fouling on the semi-permeable membrane surface.
- **Corrective Protocol:** Isolate the pressure storage tank, open the manual flush bypass valve for 5–10 minutes to clear surface precipitates, and measure high-pressure line input vs waste-line ratio. If TDS reduction fails after flush, membrane replacement is required.
    """

def spatial_description(detected) -> str:
    if not detected:
        return 'NO IMAGE PROVIDED'
    for item in detected:
        item['mean_x'] = (item['box']['x_max'] + item['box']['x_min']) / 2 
        item['mean_y'] = (item['box']['y_max'] + item['box']['y_min']) / 2 
    sorted_flow = sorted(detected,key=lambda x: (x['mean_y'],x['mean_x']))
    flow_sequence = " -> ".join([item['name'] for item in sorted_flow])
    return f"Spatial Layout Sequence (Top-Down, Left-Right): [{flow_sequence}]."

'''
{
  "id": "a5b82c1d-6e7f-4a8b-9c0d-1e2f3a4b5c6d",
  "vector": {
    "dense": [0.0142, -0.0983, 0.4129, 0.0051],
    "sparse": {
      "indices": [102, 405, 1892, 3042, 8812],
      "values": [0.85, 1.21, 0.94, 1.45, 1.12]
    }
  },
  "payload": {
    "domain": "home_ro_triage",
    "search_keywords": "home_ro carbon_filter ro_membrane low_pure_water pure_water_drop high_tds chemical_fouling backwash auto_shutoff_valve flush_valve",
    "target_components": [
      "carbon_filter",
      "ro_membrane",
      "auto_shutoff_valve"
    ],
    "content_markdown": "### 💧 Low Pure Water Output / High TDS Recovery Triage\n\nWhen a home RO plant suffers a steep drop in **pure water production** alongside a spike in **Total Dissolved Solids (TDS)**, the system is likely suffering from cross-membrane scaling or carbon saturation.\n\n#### 🛠️ Direct Diagnostic Actions\n1. **Check Waste-to-Pure Ratio:** If the drain line is running constantly while the pure water output is a tiny trickle, inspect the **auto_shutoff_valve (ASV)**. A fouled ASV fails to backpressure the membrane, sending all raw water to the drain.\n2. **Membrane Flush Protocol:** Open up the manual flush valve for 5 continuous minutes to push out accumulated crystalline scaling on the surface of the **ro_membrane** sheet.\n3. **Carbon Pre-Filter Check:** Ensure the block **carbon_filter** isn't clogged with heavy sediment, which starves the booster pump of the structural feed pressure ($<40\\text{ PSI}$) required to force water molecules across the osmotic barrier."
  }
}
'''
print(spatial_description(yolo_search('hi','hi')))
