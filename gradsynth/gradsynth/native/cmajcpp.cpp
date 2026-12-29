// Cmajor -> C++ using the official compiler front end and C++ generator, without LLVM.
#include "cmajor/API/cmaj_Program.h"
#include "cmajor/API/cmaj_Engine.h"
#include <fstream>
#include <iostream>
#include <sstream>

int main (int argc, char** argv)
{
    if (argc < 3) { std::cerr << "usage: cmajcpp out.cpp in.cmajor...\n"; return 2; }

    cmaj::DiagnosticMessageList messages;
    cmaj::Program program;

    for (int i = 2; i < argc; ++i)
    {
        std::ifstream f (argv[i], std::ios::binary);
        std::stringstream s;
        s << f.rdbuf();
        if (! f || ! program.parse (messages, argv[i], s.str())) { std::cerr << messages.toString() << "\n"; return 1; }
    }

    auto engine = cmaj::Engine::create ("cpp");
    engine.setBuildSettings (cmaj::BuildSettings().setFrequency (44100).setMaxFrequency (192000).setMaxBlockSize (512).setEventBufferSize (32).setSessionID (1));

    if (! engine.load (messages, program, {}, {})) { std::cerr << messages.toString() << "\n"; return 1; }

    // Endpoints without a handle are treated as unused and stripped.
    for (auto& e : engine.getInputEndpoints())   (void) engine.getEndpointHandle (e.endpointID);
    for (auto& e : engine.getOutputEndpoints())  (void) engine.getEndpointHandle (e.endpointID);

    auto result = engine.generateCode ("cpp", "{\"classname\":\"Synth\"}");
    if (result.generatedCode.empty()) { std::cerr << result.messages.toString() << "\n"; return 1; }
    std::ofstream (argv[1], std::ios::binary) << result.generatedCode;
    return 0;
}
