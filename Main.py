import tkinter as tk
from tkinter import messagebox, filedialog
from tkinter import ttk
import os
import json
import subprocess
import sys
from pathlib import Path
# conda_env_name = "py37env"
# conda_exe_path = r"C:\Users\Asus\miniconda3\_conda.exe"    #change it with your conda path
class ConversionPipelineApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Conversion Pipeline")
        self.geometry("600x450")
        self.resizable(False, False)
        self.args = ""
        self.step_path = None       # will store full path of selected STEP file
        self.texture_path = None    # will store full path of selected texture image
        
        self._create_styles()
        self._create_widgets()

    def _create_styles(self):
        style = ttk.Style(self)
        style.theme_use('clam')
        style.configure('TLabelFrame', padding=(10, 10))
        style.configure('TButton', padding=6)
        style.configure('TCheckbutton', padding=4)
        style.configure('TEntry', padding=4)

    def _create_widgets(self):
        # Input Configuration Frame
        input_frame = ttk.LabelFrame(self, text="Input Configuration")
        input_frame.pack(fill='x', padx=20, pady=10)
        input_frame.columnconfigure(1, weight=1)

        # STEP file selector
        self.step_file_var = tk.StringVar()
        ttk.Button(input_frame, text="Choose STEP File", command=self._choose_step_file).grid(row=0, column=0, sticky='w')
        ttk.Entry(input_frame, textvariable=self.step_file_var, state='readonly').grid(row=0, column=1, padx=10)

        # Texture option
        self.texture_enabled = tk.BooleanVar(value=False)
        self.texture_file_var = tk.StringVar()
        chk_tex = ttk.Checkbutton(input_frame, text="Append Texture", variable=self.texture_enabled, command=self._toggle_texture)
        chk_tex.grid(row=1, column=0, sticky='w', pady=5)
        self.btn_texture = ttk.Button(input_frame, text="Choose Texture Image", command=self._choose_texture, state='disabled')
        self.btn_texture.grid(row=1, column=1, sticky='w', padx=10)

        # Separator
        ttk.Separator(self, orient='horizontal').pack(fill='x', padx=20, pady=5)

        # Options Frame
        options_frame = ttk.LabelFrame(self, text="Options")
        options_frame.pack(fill='x', padx=20, pady=10)
        options_frame.columnconfigure(1, weight=1)

        # Tolerance
        ttk.Label(options_frame, text="Tolerance (default: 1e-5):").grid(row=0, column=0, sticky='w')
        self.tolerance_var = tk.StringVar(value='1e-5')
        ttk.Entry(options_frame, textvariable=self.tolerance_var, width=10).grid(row=0, column=1, sticky='w')

        # Simplification
        self.simplify_enabled = tk.BooleanVar(value=False)
        chk_simp = ttk.Checkbutton(options_frame, text="Apply Simplification", variable=self.simplify_enabled, command=self._toggle_simplify)
        chk_simp.grid(row=1, column=0, sticky='w', pady=5)
        self.simplify_var = tk.StringVar(value='0')
        self.entry_simplify = ttk.Entry(options_frame, textvariable=self.simplify_var, width=10, state='disabled')
        self.entry_simplify.grid(row=1, column=1, sticky='w')



        # Deflection
        self.deflection_enabled = tk.BooleanVar(value=False)
        chk_defl = ttk.Checkbutton(options_frame, text="Deflection", variable=self.deflection_enabled, command=self._toggle_deflection)
        chk_defl.grid(row=2, column=0, sticky='w', pady=5)

        self.deflection_var = tk.StringVar(value='0.1')
        self.entry_deflection = ttk.Entry(options_frame, textvariable=self.deflection_var, width=10, state='disabled')
        self.entry_deflection.grid(row=2, column=1, sticky='w')

        
        # Output formats
        fmt_frame = ttk.LabelFrame(options_frame, text="Output Formats")
        fmt_frame.grid(row=3, column=0, columnspan=2, pady=5, sticky='ew')
        self.format_obj = tk.BooleanVar(value=True)
        self.format_ply = tk.BooleanVar(value=False)
        self.format_stl = tk.BooleanVar(value=False)
        self.format_glb = tk.BooleanVar(value=False)
        self.format_FBX=  tk.BooleanVar(value=False)
        ttk.Checkbutton(fmt_frame, text="OBJ (default)", variable=self.format_obj).grid(row=0, column=0, padx=5, pady=2)
        ttk.Checkbutton(fmt_frame, text="PLY", variable=self.format_ply).grid(row=0, column=1, padx=5, pady=2)
        ttk.Checkbutton(fmt_frame, text="STL", variable=self.format_stl).grid(row=0, column=2, padx=5, pady=2)
        ttk.Checkbutton(fmt_frame, text="glb/GLTF", variable=self.format_glb).grid(row=0, column=3, padx=5, pady=2)
        ttk.Checkbutton(fmt_frame, text="FBX", variable=self.format_FBX).grid(row=0, column=4, padx=5, pady=2)

        # Include Joints Option
        self.include_joints = tk.BooleanVar(value=False)
        chk_joints = ttk.Checkbutton(options_frame, text="Include Kinematic Joints", variable=self.include_joints)
        chk_joints.grid(row=4, column=0, sticky='w', pady=5)


        # Convert Button
        self.btn_convert = ttk.Button(self, text="Convert", command=self._convert)
        self.btn_convert.pack(pady=10)

    def _choose_step_file(self):
        fname = filedialog.askopenfilename(filetypes=[("STEP files", "*.stp *.step")])
        if fname:
            self.step_path=fname
            self.step_file_var.set(os.path.basename(fname))
            self.args += f' --input "{fname}"'
    
    def _toggle_texture(self):
        state = 'normal' if self.texture_enabled.get() else 'disabled'
        self.btn_texture.config(state=state)

    def _choose_texture(self):
        fname = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg")])
        if fname:
            self.texture_file_var.set(os.path.basename(fname))
            self.args += f' --texture "{fname}"'

    def _toggle_simplify(self):
        state = 'normal' if self.simplify_enabled.get() else 'disabled'
        self.entry_simplify.config(state=state)

    def _toggle_deflection(self):
        state = 'normal' if self.deflection_enabled.get() else 'disabled'
        self.entry_deflection.config(state=state)

    def _is_number_between_0_and_1(self, text):
        try:
            num = float(text)
            return 0 < num <= 1
        except ValueError:
            return False

    def _convert(self):
        # Validate simplification value
        t=True
       
        if self.simplify_enabled.get():
            val = self.simplify_var.get()
            
            if not self._is_number_between_0_and_1(val):
                messagebox.showwarning("Warning", "Simplification value must be between 0 and 1. Using default 0.")
                t=False
            self.args += f" --simplify {val}"
        else:
            self.args += f" --simplify {0}"
        # Tolerance
        tol = self.tolerance_var.get()
        if (float(tol)<0):
                messagebox.showwarning("Warning", "tolerance must be >0")
                t=False
        self.args += f" --merge-tolerance {tol}"

        #Deflection     
        if self.deflection_enabled.get():
            deflec = self.deflection_var.get()
            if (float(deflec)<0):
                messagebox.showwarning("Warning", "Deflection must be >0")
               
            self.args += f" --deflection {deflec}"
        else:
            self.args += f" --deflection {0.1}"




        # Formats
        formats = []
        formats.append("obj")
        if self.format_ply.get(): formats.append("ply")
        if self.format_stl.get(): formats.append("stl")
        if self.format_glb.get(): formats.append("glb")
        if self.format_FBX.get(): formats.append("fbx")
        self.args += " --formats " + " ".join(formats)

        if(t and self.include_joints.get() and self.step_path):
            print("[++++]kinematic")
            if(self.format_glb.get() or self.format_FBX.get()or True):
                print(self.step_path)
                output_json_path = "./result/" + os.path.splitext(os.path.basename(self.step_file_var.get()))[0] + ".json"
                project_root = Path(__file__).resolve().parent
                command = [
                    sys.executable,
                    "-u",
                    "-m", "kinematic.main_kinematic_inference",  
                    self.step_path,
                    output_json_path
                ]

                try:
                    subprocess.run(command, check=True, cwd=str(project_root))
                    print("✅ json file Done")
                except subprocess.CalledProcessError as e:
                    print("❌ failed to get json file")
                    print(e)
                    

                     
        
                
        # Run conversion
        if(t):
            cmd = f"python pipeline.py{self.args}"
            print(cmd)
            exit=os.system(cmd)
            if exit ==0:
                messagebox.showinfo("Info", "conersion complete")
            else:
                messagebox.showerror("Error", "Invalid entries") 
        # Reset args
        self.args = ""
        self.step_file_var.set("")

        

if __name__ == '__main__':
    app = ConversionPipelineApp()
    app.mainloop()
