import { useEffect, useState } from 'react';
import { io } from 'socket.io-client';
import BotController from './components/BotControl';
import './App.css';

function App() {
  const [socket, setSocket] = useState(null);
  const [bots, setBots] = useState({});

  useEffect(() => {
    const newSocket = io("http://localhost:5000");
    setSocket(newSocket);

    newSocket.on("robot_update", (data) => {
      setBots(data);
    });

    return () => newSocket.close();
  }, []);

  return (
    <div className="App">
      <h1>Base Station</h1>
      {Object.keys(bots)
        .sort((a, b) => parseInt(a) - parseInt(b))
        .map((botId) => (
          <BotController
            key={botId}
            botId={botId}
            socket={socket}
            botData={bots[botId]}
          />
        ))}
    </div>
  );
}

export default App;
