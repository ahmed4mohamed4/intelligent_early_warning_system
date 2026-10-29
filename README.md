<div align="center">

# Intelligent Early Warning System

**Created with the help of**

[Ahmed Mohamed](https://github.com/ahmed4mohamed4) ·
[Ahmed Hossam](https://github.com/ahmedh0ssam-ml) ·
[Rofaida Badawy](https://github.com/rofaida-badawy) ·
[Sara Fouda](https://github.com/Sarahfouda115) ·
[Sara Elsayed](https://github.com/Sara-e1sayed) ·
[Kareem Hesham](https://github.com/kareemhas16-sketch)

</div>



<div align="center">
    <img src= "./assets/images/image.jpeg"  alt= "image" width="300" height="300">
    <img src="./assets//gif/2.gif" alt="gif" height="300" width= "300">
</div>


<br>
<hr> 
<br>

> Project Structure

```txt
.
├── assets # Images - GIF - etc
│   ├── gif
│   │   ├── 1.gif
│   │   ├── 2.gif
│   │   └── 3.gif
│   └── images
│       └── image.jpeg
│
├── data # Data
│   ├── README.md
│   └── sepsis_icu_synthetic.csv
│
├── docs # Proposal - Docs - Project Plan - etc
│   ├── project_planning_and_management
│   │   ├── KPIs.pdf
│   │   ├── Project_Plan_AI_Emergency_Decision_Support_System.pdf
│   │   ├── proposal.pdf
│   │   ├── Risk_Assessment_and_Mitigation_Plan.pdf
│   │   └── Task_Assignment_and_Roles.pdf
│   │
│   └── requirements_gathering
│       ├── Functional_Requirements.pdf
│       ├── Non_Functional_Requirements.pdf
│       ├── Stakeholder_Analysis.pdf
│       └── User_Stories_and_Use_Cases.pdf
│
├── notebooks # Notebooks for the models and work on the data
│   ├── data_understanding.ipynb
│   └── README.md
│
├── README.md
└── requirements.txt

```

<br>
<hr> 
<br>

> setup

1. Clone the repository and open its folder. 
```bash
git clone https://github.com/ahmed4mohamed4/intelligent_early_warning_system.git
```

```bash
cd intelligent_early_warning_system
```

2. Create a virtual environment.
```bash
python -m venv .venv
```

3. Activate the virtual environment.
```bash
source .venv/bin/activate # Linux | MacOS
```

```cmd
.venv\Scripts\activate.bat # Windows: CMD
```

```PowerShell
.\.venv\Scripts\Activate.ps1 # Windows: PowerShell
```

4. Install the dependencies.
```bash
pip install -r requirements.txt
```
