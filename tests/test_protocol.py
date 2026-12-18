from rpm.protocol import format_line, parse_line

LINE = "DATA,633017,1,134051,72.60,78,-6108,-11052,11860,-289,-87,-67,0,2100,2080,0,35.20"


def test_parse_valid_line():
    rec = parse_line(LINE)
    assert rec["timestamp"] == 633017 and rec["bpm"] == 72.6 and rec["ecg_raw"] == 2100 and rec["hrv"] == 35.2


def test_rejects_header_noise_and_wrong_length():
    assert parse_line("DATA,timestamp,finger,ir,bpm,avg_bpm,ax,ay,az,gx,gy,gz,ecgLeadsOff,ecgRaw,ecgSmoothed,buzzer,hrv") is None
    assert parse_line("MAX30102 detected.") is None
    assert parse_line("DATA,1,2,3") is None


def test_round_trip():
    assert parse_line(format_line(parse_line(LINE))) == parse_line(LINE)
