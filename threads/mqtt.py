import json
import time
import threading

import paho.mqtt.client as mqtt

class MQTT_Thread(threading.Thread):
    def __init__(self, in_q, out_q, shutdown_event):
        super().__init__()
        self._stop_event = shutdown_event
        self.in_q = in_q
        self.out_q = out_q
        self.mqttc = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

    def run(self):
        self.mqttc.on_connect = self.on_connect
        self.mqttc.on_message = self.on_message
        self.mqttc.connect("192.168.8.214", 1883)
        self.mqttc.loop_start()
        
        while not self._stop_event.is_set():
            command = self.in_q.get()
            self.mqttc.publish(f"/commands/bot{command['target']}", command["PWM"])
            
            # mirror the pwm and capture it back
            # self.out_q.put(str({
            #     "id": command["target"],
            #     "PWM": command["PWM"]
            # }))

        self.mqttc.loop_stop()
        self.mqttc.disconnect()
        
    def on_connect(self, client, userdata, flags, reason_code, properties):
        client.subscribe("/status")
        client.subscribe("/angular")

    def on_message(self, client, userdata, message):
        payload = message.payload.decode()
        self.out_q.put(payload)