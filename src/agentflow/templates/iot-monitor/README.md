# {{project_name}}

Watches pump readings. Plain code drops the normal ones; an abnormal one starts two specialists
at the same time and ends in one typed work order.

```
python demo.py
```

The demo runs offline with scripted replies. To use a real model, copy `.env.example` to
`.env`, fill in one block, and run:

```
agentflowkit run app:pipe "Pump P2: 64 C, vibration 9.8 mm/s"
python mqtt_main.py localhost pumps/+/readings
```

## Change it

- Your sensors: the `Reading` model, the rule and the prompt are in `sensors.py`.
- The live version needs `pip install "agentflowkit[mqtt]"` and an MQTT broker.
- Anyone who can publish to the topic writes part of the prompt, so restrict who can.

## Test it

```
pip install -e ".[dev]"
pytest
```

The tests use `agentflow.testing.FakeLLM`: no key, no network, the same result every time.
