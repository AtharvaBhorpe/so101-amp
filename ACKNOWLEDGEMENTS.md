# Acknowledgements

so101-amp is licensed under the Apache License, Version 2.0 (`LICENSE`). The parts below come
from, or are adapted from, other people's work and keep their own terms.

## Apple's AMP (design, and a small amount of adapted text)

This project follows the design of **AMP1** and **AMP1+** from *On Agentic Manipulation Policies*
(arXiv:2611.09892) and its code release, <https://github.com/apple-aiml-research/ml-amp>:
the persistent Python kernel with `rh` and `ep`, the SDK's call names and conventions, the
structure of the episode prompt, the assistive harness, the overlays, and the practice and debrief
procedure. If you use this project in research, please cite their paper.

The code here was written for the SO-101 and is not Apple's. A comparison against `ml-amp`
(commit `20091d7`) found short passages that are the same or nearly the same, adapted from it:

- `agent/prompt.md`: a few sentences, from `src/amp/agents/prompts/amp1.md`
- `agent/reference_basic.md`, `agent/reference_assistive.md`: call signatures and some table
  rows, from the AMP1 SDK references
- `agent/debrief.md`: a few sentences, from `src/amp/practice/debrief.py`
- `amp101/agent.py`: tool names and descriptions, from `src/amp/agents_text/tools.py`
- `amp101/rh.py`: a few lines of the box helper, from the AMP1 assistive client

Those passages are used under Apple's licence for the AMP software, reproduced here:

```
Copyright (C) 2026 Apple Inc. All Rights Reserved.

IMPORTANT:  This Apple software is supplied to you by Apple
Inc. ("Apple") in consideration of your agreement to the following
terms, and your use, installation, modification or redistribution of
this Apple software constitutes acceptance of these terms.  If you do
not agree with these terms, please do not use, install, modify or
redistribute this Apple software.

In consideration of your agreement to abide by the following terms, and
subject to these terms, Apple grants you a personal, non-exclusive
license, under Apple's copyrights in this original Apple software (the
"Apple Software"), to use, reproduce, modify and redistribute the Apple
Software, with or without modifications, in source and/or binary forms;
provided that if you redistribute the Apple Software in its entirety and
without modifications, you must retain this notice and the following
text and disclaimers in all such redistributions of the Apple Software.
Neither the name, trademarks, service marks or logos of Apple Inc. may
be used to endorse or promote products derived from the Apple Software
without specific prior written permission from Apple.  Except as
expressly stated in this notice, no other rights or licenses, express or
implied, are granted by Apple herein, including but not limited to any
patent rights that may be infringed by your derivative works or by other
works in which the Apple Software may be incorporated.

The Apple Software is provided by Apple on an "AS IS" basis.  APPLE
MAKES NO WARRANTIES, EXPRESS OR IMPLIED, INCLUDING WITHOUT LIMITATION
THE IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY AND FITNESS
FOR A PARTICULAR PURPOSE, REGARDING THE APPLE SOFTWARE OR ITS USE AND
OPERATION ALONE OR IN COMBINATION WITH YOUR PRODUCTS.

IN NO EVENT SHALL APPLE BE LIABLE FOR ANY SPECIAL, INDIRECT, INCIDENTAL
OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) ARISING IN ANY WAY OUT OF THE USE, REPRODUCTION,
MODIFICATION AND/OR DISTRIBUTION OF THE APPLE SOFTWARE, HOWEVER CAUSED
AND WHETHER UNDER THEORY OF CONTRACT, TORT (INCLUDING NEGLIGENCE),
STRICT LIABILITY OR OTHERWISE, EVEN IF APPLE HAS BEEN ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

This project is not affiliated with, sponsored by or endorsed by Apple Inc.

## SO-101 robot description

`assets/so101/so101_new_calib.urdf` is from TheRobotStudio's SO-ARM100 project
(<https://github.com/TheRobotStudio/SO-ARM100>), Apache License 2.0.

## pgripper description and calibration

The parallel gripper's geometry, the wrist camera's intrinsics, the motor calibration and the
joint limits come from <https://github.com/AtharvaBhorpe/so_arm101_pgripper>, which carries its
own attributions for the NormaCore pgripper parts. `assets/twin/so_arm101_pgripper.urdf` is
generated from that repository's Xacro files and refers to its meshes, which are not included
here.

## Models and libraries used but not distributed

- **SAM 3** (`facebook/sam3`), downloaded from Hugging Face on first use under Meta's licence
  for the model.
- **LeRobot** (Apache-2.0), **depthai** (MIT), **Rerun** (MIT or Apache-2.0),
  **OpenCV** (Apache-2.0), **NumPy**, **SciPy**, **PyTorch** and **transformers**, installed as
  dependencies under their own licences.
