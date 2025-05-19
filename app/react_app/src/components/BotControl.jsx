import { useEffect, useState } from "react";

export default function BotController({ botId, socket, botData, groupPwm=null }) {
  const [pwm, setPwm] = useState(0);

  useEffect(() => {
    if (groupPwm !== null) {
      setPwm(groupPwm);
    }
  }, [groupPwm]);

  const sendCommand = (valueStr) => {
    let value = parseInt(valueStr, 10);
    if (isNaN(value)) value = 0;
    value = Math.max(0, Math.min(255, value));
    setPwm(value);
    socket.emit("command", { target: botId, PWM: value });
  };

  const handleSlider = (e) => sendCommand(e.target.value);
  const handleInput = (e) => setPwm(e.target.value);
  const handleKeyDown = (e) => {
    if (e.key === "Enter") sendCommand(e.target.value);
  };

  const angular_velocity = botData["angular"] ?? 0;
  const status = botData["status"] ?? false;
  const position = botData["position"];
  const [x, y] = position ?? ["?", "?"];

  return (
    <div className="bot-card" style={{ border: "1px solid gray", margin: "10px", padding: "10px", borderRadius: "10px" }}>
      <h2>Bot {botId}</h2>
      <label>Slider: </label>
      <input
        type="range"
        min="0"
        max="255"
        value={pwm}
        onChange={handleSlider}
      />
      <br />
      <label>PWM: </label>
      <input
        type="number"
        min="0"
        max="255"
        value={pwm}
        onChange={handleInput}
        onKeyDown={handleKeyDown}
      />
      <p>Angular Velocity: {angular_velocity ?? 0}</p>
      <p>Position: ({x}, {y})</p>
      <p>Status: <span style={{ color: status ? "green" : "red" }}>{status ? "Active" : "Offline"}</span></p>
    </div>
  );
}
