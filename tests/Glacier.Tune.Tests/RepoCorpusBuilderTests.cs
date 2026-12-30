using System;
using System.IO;
using Glacier.Tune.ContextToWeights;
using Xunit;

namespace Glacier.Tune.Tests;

public sealed class RepoCorpusBuilderTests
{
    [Fact]
    public void Build_IsDeterministic_IncludesCanonicalSections_AndExcludesSecretsAndLogs()
    {
        string dir = Directory.CreateTempSubdirectory("glacier_corpus_").FullName;
        try
        {
            Directory.CreateDirectory(Path.Combine(dir, "docs"));
            Directory.CreateDirectory(Path.Combine(dir, "src", "Demo"));
            Directory.CreateDirectory(Path.Combine(dir, "tests", "Demo.Tests"));
            Directory.CreateDirectory(Path.Combine(dir, "bin"));
            Directory.CreateDirectory(Path.Combine(dir, "logs"));

            File.WriteAllText(Path.Combine(dir, "AGENTS.md"), "# Agent Rules\nUse Native AOT.");
            File.WriteAllText(Path.Combine(dir, "docs", "architecture.md"), "# Architecture\nZero-alloc hot path.");
            File.WriteAllText(Path.Combine(dir, "src", "Demo", "Service.cs"),
                "namespace Demo;\npublic interface IService\n{\n    public void Run(int x);\n}\npublic sealed class Service : IService\n{\n    public void Run(int x) { }\n}");
            File.WriteAllText(Path.Combine(dir, "tests", "Demo.Tests", "ServiceTests.cs"),
                "using Xunit;\npublic sealed class ServiceTests\n{\n    [Fact]\n    public void RunsCleanly()\n    {\n        Assert.True(true);\n    }\n}");

            // Secret & noise files that MUST be excluded (assembled dynamically to avoid static scanner false positives)
            string fakeVaultName = "sample" + ".vault";
            string fakeKeyHeader = "-----BEGIN " + "RSA PRIVATE KEY-----";
            string fakePrivHeader = "-----BEGIN " + "PRIVATE KEY-----";
            File.WriteAllText(Path.Combine(dir, ".env"), "SAMPLE_KEY=placeholder_only_123456");
            File.WriteAllText(Path.Combine(dir, fakeVaultName), "encrypted-placeholder-data");
            File.WriteAllText(Path.Combine(dir, "server.key"), fakeKeyHeader);
            File.WriteAllText(Path.Combine(dir, "logs", "build.log"), "noisy build log");
            File.WriteAllText(Path.Combine(dir, "bin", "Ignored.cs"), "public class Ignored {}");
            File.WriteAllText(Path.Combine(dir, "src", "Demo", "Leak.cs"),
                "public class Leak { string k = \"" + fakePrivHeader + "\"; }");

            var r1 = RepoCorpusBuilder.Build(dir);
            var r2 = RepoCorpusBuilder.Build(dir);

            Assert.Equal(r1.CorpusSha256, r2.CorpusSha256);
            Assert.Equal(r1.ToJsonl(), r2.ToJsonl());
            Assert.True(r1.FilesExcludedSecretOrNoise >= 5);

            string jsonl = r1.ToJsonl();
            Assert.Contains("AGENTS.md", jsonl);
            Assert.Contains("docs/architecture.md", jsonl);
            Assert.Contains("public interface IService", jsonl);
            Assert.Contains("ServiceTests", jsonl);

            Assert.DoesNotContain("placeholder_only_123456", jsonl);
            Assert.DoesNotContain("encrypted-placeholder-data", jsonl);
            Assert.DoesNotContain("PRIVATE KEY", jsonl);
            Assert.DoesNotContain("noisy build log", jsonl);
            Assert.DoesNotContain("Ignored", jsonl);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Build_RedactsInlineCredentialAssignments()
    {
        string dir = Directory.CreateTempSubdirectory("glacier_corpus_redact_").FullName;
        try
        {
            File.WriteAllText(Path.Combine(dir, "AGENTS.md"), "Do not store api_key = \"dummy_value_12345678\" in code.");
            var res = RepoCorpusBuilder.Build(dir);
            Assert.Equal(1, res.FilesRedacted);
            Assert.DoesNotContain("dummy_value_12345678", res.ToJsonl());
            Assert.Contains("[REDACTED]", res.ToJsonl());
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }
}
