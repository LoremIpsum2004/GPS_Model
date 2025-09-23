from pprint import pprint
import numpy as np

times = [int(x) for x in np.linspace(0, 43200, 73)]

def parse_gps_almanac(filename):
    satellites = []
    with open(filename, 'r') as f:
        lines = f.readlines()
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith('05 08 2025'):  # Skip header lines
            i += 1
            continue
        # Parse line 2: satellite parameters part 1
        fields2 = line.split()
        if len(fields2) != 11:
            raise ValueError(f"Invalid number of fields in line {i+1}: expected 11, got {len(fields2)}")
        
        prn = int(fields2[0])
        health = int(fields2[1])
        gps_week = int(fields2[2])
        toa = int(fields2[3])
        almanac_day = int(fields2[4])
        almanac_month = int(fields2[5])
        almanac_year = int(fields2[6])
        almanac_time = float(fields2[7])
        delta_t = float(fields2[8])
        dot_delta_t = float(fields2[9])
        dot_omega = float(fields2[10])
        
        # Move to next line (line 3: satellite parameters part 2)
        i += 1
        if i >= len(lines):
            raise ValueError("Unexpected end of file: missing parameter line")
        line3 = lines[i].strip()
        fields3 = line3.split()
        if len(fields3) != 6:
            raise ValueError(f"Invalid number of fields in line {i+1}: expected 6, got {len(fields3)}")
        
        omega0 = float(fields3[0])
        i_inclination = float(fields3[1])
        w_perigee = float(fields3[2])
        e_eccentricity = float(fields3[3])
        sqrt_a = float(fields3[4])
        m0 = float(fields3[5])
        
        # Create dictionary for the satellite
        sat = {
            'PRN': prn,                         # Номер PRN
            'health': health,                   # Обобщенный признак здоровья
            'GPS_week': gps_week,               # Неделя GPS (альманаха)
            'toa': toa,                         # Время недели (альманаха), c
            'almanac_day': almanac_day,         # Число
            'almanac_month': almanac_month,     # Месяц
            'almanac_year': almanac_year,       # Год
            'almanac_time': almanac_time,       # Время Альманаха, c
            'delta_t': delta_t,                 # Поправка времени КА GPS относительно системного времени, с
            'dot_delta_t': dot_delta_t,         # Скорость поправки времени КА GPS относительно системного времени, с/с
            'dot_Omega': dot_omega,             # Скорость долготы узла, полуциклы/с

            'Omega0': omega0,                   # Долгота узла, полуциклы
            'i': i_inclination,                 # I - наклонение, полуциклы
            'w': w_perigee,                     # w - аргумент перигея, полуциклы
            'e': e_eccentricity,                # E - эксцентриситет
            'sqrt_A': sqrt_a,                   # Корень из большой полуоси, м**0.5
            'M0': m0                            # M0 - средняя аномалия, полуциклы
        }
        satellites.append(sat)
        i += 1
    
    return satellites

satellites = parse_gps_almanac('mcct_250805.agp')

#pprint(satellites[-1])