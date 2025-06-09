# Starting the MQTT Broker

1. Open a **Command Prompt** (CMD)  
    <img src="imgs/cmd.jpg" width="400"/>

2. Enter in:
   ```bash
    cd "C:\Program Files\mosquitto"`
   ```

    After entering in the command, you should see this:  
    <img src="imgs/cd_mosquitto.jpg" width="400"/>

4. Enter in:
   ```bash 
    mosquitto -c mosquitto.conf -v
   ```

    After entering in the command, you should see this:  
    <img src="imgs/mosquitto_start.jpg" width="400"/>

# Starting the Webpage and Main program

4. Open Visual Studio Code  
   <img src="imgs/vscode.jpg" width="100"/>

5. Open a new Terminal (In the upper left-hand corner)  
   <img src="imgs/terminal.jpg" width="400"/>

   (Make sure it says **Powershell** AND current working directory is: `PS C:\Users\Active Matter Lab\Desktop\robotic-spinners>`)  
   <img src="imgs/cd_robotic_spinner.png" width="800"/>  
   If not, do:
   ```bash
   cd \Users\"Active Matter Lab"\Desktop\robotic-spinners
   ```

# Starting the Webpage

6. Enter in:  
   ```bash
   cd app/react_app
   ```

8. Enter in:  
   ```bash
   npm start
   ```

    <img src="imgs/npm_start.jpg" width="400"/>    
    (You should see this. Note: This could take up to a minute)

10. Open your favorite browser and enter in:  
    ```bash
    http://localhost:3000
    ```

    <img src="imgs/webpage.jpg" width="400"/>

# Starting the Main Script

9. Open a new Powershell terminal by clicking on the plus symbol next to _powershell_  
    <img src="imgs/new_powershell.png" width="400"/>  

11. Activate the virtual environment using:  
    ```bash
    .\.venv\Scripts\activate
    ``` 

    <img src="imgs/venv.png" width="400"/>    
    Make sure you see (.venv)

13. Then start the main server:  
    ```bash
    python main.py
    ```

# Starting the ESP32 Bots

The ESP32s should connect to the MQTT Broker once they have Power. In the Command Prompt where you started the MQTT Broker, you should see something like this:  
<img src="imgs/start_bot.png" width="400"/>  
(Note the “Received SUBSCRIBE from esp32-client-0” part)

**Important Notes**  
- If the ESP32 begins flashing different colors of the rainbow, you may need to re-upload the Arduino Script. To do so, first plug in a USB-C type connector into the problem bot and open up the Arduino IDE:  
  <img src="imgs/arduino_ide.png" width="400"/>

  In the top left corner you should see something like this to indicate it is connected:  
  <img src="imgs/select_arduino.png" width="400"/>  
  If it is not showing up, you may need to click the reset button (small white button near the USB-C connector).

  Make sure to enter in the correct ID number that corresponds to the AprilTag (You can check the AprilTag ID by showing the ID to the Camera or looking it up here):  
  <img src="imgs/set_id.png" width="400"/>
