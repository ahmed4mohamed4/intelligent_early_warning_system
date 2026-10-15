# Intelligent early warning system



<div align="center">
    <img src= "./assets/images/image.jpeg"  alt= "image" width="300" height="300">
    <img src="./assets/gif/1.gif" alt="gif" height="300" width= "300">
    <img src="./assets//gif/2.gif" alt="gif" height="300" width= "300">
</div>


<br>
<hr> 
<br>

> Project Structure
```txt
.
├── assets # Images - GIF - etc
│   └── image.jpeg
│
├── data # Data
│   ├── README.md
│   └── sepsis_icu_synthetic.csv
│
├── docs # Proposal - Docs - Project Plan - etc
│   └── 'Project Proposal.pdf'
│
├── model # Notebooks and py files for the models
│   ├── main.ipynb
│   └── README.md
│
├── README.md # Documentation
└── requirements.txt # dependencies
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
