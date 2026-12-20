"""교실 1개짜리 EnergyPlus 모델(epJSON) 생성기.

epJSON = IDF와 같은 내용인데 '필드 이름'이 붙은 JSON 형식 (E+ 9.x 이후 직접 실행 가능).
IDF는 필드 '순서'로 읽어야 해서 틀리기 쉽지만, epJSON은 이름으로 쓰므로 Python으로 고치기 편하다.

모델 한 줄 요약
  - 9 m x 8 m x 3 m 교실 (72 m2), 남향 외벽 + 창문 9 m2, 지붕은 외기 접함(최상층 가정)
  - 나머지 벽/바닥은 Adiabatic(단열) = 옆 교실과 같은 온도라고 가정. 콘크리트라 '열용량'은 그대로 남는다.
  - 냉방 설비는 ZoneHVAC:IdealLoadsAirSystem (이상적 부하 시스템): 설정온도를 맞추는 데 필요한 열량만 계산.
    -> 우리 연구의 핵심은 '설비'가 아니라 '언제 냉방하느냐' 이므로 설비 모델은 가장 단순하게.
  - 제어 입력 = 냉방 설정온도 스케줄 (CSV 파일에서 읽음) -> 케이스마다 CSV만 바꾸면 된다.
"""
import json, sys

def vtx(pts):
    return [{"vertex_x_coordinate": x, "vertex_y_coordinate": y, "vertex_z_coordinate": z} for x, y, z in pts]

def build(csv_path, run_year=2026, begin=(7, 1), end=(8, 31)):
    m = {}
    def add(kind, name, **f):
        m.setdefault(kind, {})[name] = f

    add("Version", "Version 1", version_identifier="26.1")
    add("SimulationControl", "SimControl",
        do_zone_sizing_calculation="No", do_system_sizing_calculation="No",
        do_plant_sizing_calculation="No", run_simulation_for_sizing_periods="No",
        run_simulation_for_weather_file_run_periods="Yes")
    add("Building", "Classroom Building", north_axis=0, terrain="City",
        loads_convergence_tolerance_value=0.04, temperature_convergence_tolerance_value=0.4,
        solar_distribution="FullExterior", maximum_number_of_warmup_days=25, minimum_number_of_warmup_days=6)
    add("Timestep", "Timestep 1", number_of_timesteps_per_hour=4)          # 15분 간격
    add("GlobalGeometryRules", "GGR", starting_vertex_position="UpperLeftCorner",
        vertex_entry_direction="Counterclockwise", coordinate_system="Relative")
    add("RunPeriod", "Summer", begin_month=begin[0], begin_day_of_month=begin[1], begin_year=run_year,
        end_month=end[0], end_day_of_month=end[1], end_year=run_year,
        use_weather_file_holidays_and_special_days="No", use_weather_file_daylight_saving_period="No",
        apply_weekend_holiday_rule="No", use_weather_file_rain_indicators="Yes",
        use_weather_file_snow_indicators="Yes")

    # ---------- 스케줄 ----------
    add("ScheduleTypeLimits", "Any Number", numeric_type="Continuous")
    add("Schedule:Constant", "Always On", schedule_type_limits_name="Any Number", hourly_value=1)
    add("Schedule:Constant", "Ctrl Type", schedule_type_limits_name="Any Number", hourly_value=2)  # 2 = SingleCooling
    add("Schedule:Constant", "Activity", schedule_type_limits_name="Any Number", hourly_value=120)  # W/인
    common = dict(schedule_type_limits_name="Any Number", file_name=csv_path, rows_to_skip_at_top=1,
                  number_of_hours_of_data=8760, column_separator="Comma",
                  interpolate_to_timestep="No", minutes_per_item=15)
    add("Schedule:File", "Cooling Setpoint", column_number=1, **common)   # <- 제어 입력 (케이스마다 다름)
    add("Schedule:File", "Occupancy", column_number=2, **common)          # 재실률 0~1 (모든 케이스 동일)

    # ---------- 재료/구성 ----------
    add("Material", "Concrete150", roughness="MediumRough", thickness=0.15, conductivity=1.4,
        density=2200, specific_heat=900, thermal_absorptance=0.9, solar_absorptance=0.7, visible_absorptance=0.7)
    add("Material", "Concrete200", roughness="MediumRough", thickness=0.20, conductivity=1.4,
        density=2200, specific_heat=900, thermal_absorptance=0.9, solar_absorptance=0.7, visible_absorptance=0.7)
    add("Material", "Insul100", roughness="MediumRough", thickness=0.10, conductivity=0.035,
        density=30, specific_heat=1400, thermal_absorptance=0.9, solar_absorptance=0.7, visible_absorptance=0.7)
    add("WindowMaterial:SimpleGlazingSystem", "Glazing", u_factor=2.0,
        solar_heat_gain_coefficient=0.4, visible_transmittance=0.6)
    add("Construction", "ExtWall", outside_layer="Insul100", layer_2="Concrete150")   # 단열 바깥, 콘크리트 안쪽
    add("Construction", "Roof", outside_layer="Insul100", layer_2="Concrete200")
    add("Construction", "Partition", outside_layer="Concrete150")
    add("Construction", "Slab", outside_layer="Concrete200")
    add("Construction", "Window", outside_layer="Glazing")

    # ---------- 존/형상 ----------
    add("Zone", "Classroom", direction_of_relative_north=0, x_origin=0, y_origin=0, z_origin=0, type=1, multiplier=1)
    W, D, H = 9.0, 8.0, 3.0
    def surf(name, stype, cons, pts, bc="Adiabatic", sun="NoSun", wind="NoWind"):
        add("BuildingSurface:Detailed", name, surface_type=stype, construction_name=cons, zone_name="Classroom",
            outside_boundary_condition=bc, sun_exposure=sun, wind_exposure=wind,
            view_factor_to_ground="autocalculate", number_of_vertices=len(pts), vertices=vtx(pts))
    surf("South Wall", "Wall", "ExtWall", [(0, 0, H), (0, 0, 0), (W, 0, 0), (W, 0, H)], "Outdoors", "SunExposed", "WindExposed")
    surf("North Wall", "Wall", "Partition", [(W, D, H), (W, D, 0), (0, D, 0), (0, D, H)])
    surf("East Wall", "Wall", "Partition", [(W, 0, H), (W, 0, 0), (W, D, 0), (W, D, H)])
    surf("West Wall", "Wall", "Partition", [(0, D, H), (0, D, 0), (0, 0, 0), (0, 0, H)])
    surf("Floor", "Floor", "Slab", [(0, 0, 0), (0, D, 0), (W, D, 0), (W, 0, 0)])
    surf("Roof", "Roof", "Roof", [(0, 0, H), (W, 0, H), (W, D, H), (0, D, H)], "Outdoors", "SunExposed", "WindExposed")
    wp = [(1.5, 0, 2.4), (1.5, 0, 0.9), (7.5, 0, 0.9), (7.5, 0, 2.4)]      # 6 m x 1.5 m 창
    f = dict(surface_type="Window", construction_name="Window", building_surface_name="South Wall",
             view_factor_to_ground="autocalculate", multiplier=1, number_of_vertices=4)
    for i, (x, y, z) in enumerate(wp, 1):
        f[f"vertex_{i}_x_coordinate"], f[f"vertex_{i}_y_coordinate"], f[f"vertex_{i}_z_coordinate"] = x, y, z
    add("FenestrationSurface:Detailed", "South Window", **f)

    # ---------- 내부발열/침기 ----------
    z = "zone_or_zonelist_or_space_or_spacelist_name"
    add("People", "Students", **{z: "Classroom"}, number_of_people_schedule_name="Occupancy",
        number_of_people_calculation_method="People/Area", people_per_floor_area=0.42,   # 약 30명
        fraction_radiant=0.3, activity_level_schedule_name="Activity")
    add("Lights", "Lights", **{z: "Classroom"}, schedule_name="Occupancy",
        design_level_calculation_method="Watts/Area", watts_per_floor_area=10,
        return_air_fraction=0, fraction_radiant=0.37, fraction_visible=0.18)
    add("ElectricEquipment", "Equipment", **{z: "Classroom"}, schedule_name="Occupancy",
        design_level_calculation_method="Watts/Area", watts_per_floor_area=5,
        fraction_latent=0, fraction_radiant=0.3, fraction_lost=0)
    add("ZoneInfiltration:DesignFlowRate", "Infiltration", **{z: "Classroom"}, schedule_name="Always On",
        design_flow_rate_calculation_method="AirChanges/Hour", air_changes_per_hour=0.3)

    # ---------- 냉방 설비 (이상적 부하 시스템) + 서모스탯 ----------
    add("ThermostatSetpoint:SingleCooling", "Cool SP Object", setpoint_temperature_schedule_name="Cooling Setpoint")
    add("ZoneControl:Thermostat", "Classroom Thermostat", zone_or_zonelist_name="Classroom",
        control_type_schedule_name="Ctrl Type", control_1_object_type="ThermostatSetpoint:SingleCooling",
        control_1_name="Cool SP Object")
    add("ZoneHVAC:IdealLoadsAirSystem", "Classroom Ideal Loads", zone_supply_air_node_name="Classroom Supply Node",
        minimum_cooling_supply_air_temperature=13, heating_limit="NoLimit",
        cooling_limit="LimitFlowRateAndCapacity", maximum_cooling_air_flow_rate=0.5,
        maximum_total_cooling_capacity=7000,                      # 냉방 용량 상한 7 kW (예냉 때 피크가 무한정 커지지 않게)
        dehumidification_control_type="None", humidification_control_type="None")
    add("ZoneHVAC:EquipmentList", "Classroom Equip List", load_distribution_scheme="SequentialLoad",
        equipment=[{"zone_equipment_object_type": "ZoneHVAC:IdealLoadsAirSystem",
                    "zone_equipment_name": "Classroom Ideal Loads",
                    "zone_equipment_cooling_sequence": 1, "zone_equipment_heating_or_no_load_sequence": 1}])
    add("ZoneHVAC:EquipmentConnections", "Classroom Connections", zone_name="Classroom",
        zone_conditioning_equipment_list_name="Classroom Equip List",
        zone_air_inlet_node_or_nodelist_name="Classroom Supply Node",
        zone_air_node_name="Classroom Air Node", zone_return_air_node_or_nodelist_name="Classroom Return Node")

    # ---------- 출력 (15분 간격) ----------
    for v in ["Zone Mean Air Temperature", "Zone Operative Temperature",
              "Zone Ideal Loads Supply Air Total Cooling Rate",
              "Zone Lights Electricity Rate", "Zone Electric Equipment Electricity Rate",
              "Site Outdoor Air Drybulb Temperature"]:
        add("Output:Variable", v, key_value="*", variable_name=v, reporting_frequency="Timestep")
    return m

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "model.epJSON"
    csv = sys.argv[2] if len(sys.argv) > 2 else "inputs.csv"
    json.dump(build(csv), open(out, "w"), indent=1)
    print("wrote", out)
