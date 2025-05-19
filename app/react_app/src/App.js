import { useEffect, useState } from 'react';
import { io } from 'socket.io-client';
import BotController from './components/BotControl';
import './App.css';

function App() {
  const [socket, setSocket] = useState(null);
  const [bots, setBots] = useState({});
  const [groupPwm, setGroupPwm] = useState(0);

  useEffect(() => {
    const newSocket = io("http://localhost:5000");
    setSocket(newSocket);
    newSocket.on("robot_update", (data) => {
      setBots(data);
    });
    return () => newSocket.close();
  }, []);

  const handleGroupKeyDown = (e) => {
    if (e.key === 'Enter') {
      let val = parseInt(e.target.value, 10);
      if (isNaN(val)) val = 0;
      val = Math.max(0, Math.min(255, val));
      setGroupPwm(val);

      // emit to _every_ bot
      Object.keys(bots).forEach(botId => {
        socket.emit("command", { target: botId, PWM: val });
      });
    }
  };

  return (
    <div className="App">
      <h1>Base Station</h1>
      <div style={{ margin: '20px 0' }}>
        <label>All Bots PWM:</label>{' '}
        <input
          type="number"
          min="0" max="255"
          defaultValue={groupPwm}
          onKeyDown={handleGroupKeyDown}
        />
      </div>

      {Object.keys(bots)
        .sort((a, b) => parseInt(a) - parseInt(b))
        .map((botId) => (
          <BotController
            key={botId}
            botId={botId}
            socket={socket}
            botData={bots[botId]}
            groupPwm={groupPwm}
          />
        ))}
    </div>
  );
}

export default App;
